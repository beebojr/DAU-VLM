"""Build K13: acting on the kind of doubt — look closer (crop) and sub-questions (pre-declared:
docs/E_SERIES_PREDECLARATION.md, E12, 4 Nov 2026).

K06b's 7B loading, prompt and smoke test; K07's s1/s2 helpers (verbatim); K08's numerics guard and fp32 fallback.
For each of the 545 val questions (600–1144), clean picture:
  * look closer: the model gives a bounding box for the region most useful for the question; widened 25% per side (at
    least a quarter of the shorter side), cropped from the original, same short-answer prompt on the crop -> a_zoom;
  * sub-questions: up to three short questions about visual details, each answered on the full picture, then the
    original question answered with those facts in the prompt -> a_sub;
  * s1' (mean log-prob of the new answer's own generation) and s2' (1 - P(yes) self-check on the full picture);
  * LAVE judge (Flan-T5-XL, official code, same batching and parsing as K07) for a_zoom and a_sub.
Outputs in K13_outputs/: k13_actions.jsonl, k13_judge.json. Read by code/innov_eval4.py.

  python notebooks/build_k13_actions_notebook.py [LAVE_DIR]
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "notebooks"))
import build_k07_k08_notebooks as B  # noqa: E402

md, code, src, with_src, subst, find = B.md, B.code, B.src, B.with_src, B.subst, B.find
MODEL_7B = 'MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"'
OUT_NAME, MARKER = "K13_outputs", "K13_COMPLETE"
HELPERS = B.EXTRAS[:B.EXTRAS.index("XF = ")]           # K07's _trim, build_inputs, generate_answer, selfprompt_yes_prob (verbatim)

ACTIONS = r'''
import re
G_PROMPT = 'Locate the part of the image that is most useful for answering this question: "{q}". Output its bbox coordinates in JSON format.'
S_PROMPT = ('To answer the question "{q}" about this image, list up to three short questions about visual details you '
            'would need to check. Write one question per line and nothing else.')

@torch.no_grad()
def free_text(image, prompt, max_new_tokens):
    m = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
    ii, vi = process_vision_info(m)
    inp = processor(text=[text], images=ii, videos=vi, padding=True, return_tensors="pt").to(model.device)
    out = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False,
                         logits_processor=LogitsProcessorList([FiniteGuard()]))
    gen = out[0, inp["input_ids"].shape[1]:]
    txt = processor.batch_decode(gen.unsqueeze(0), skip_special_tokens=True)[0]
    g = inp["image_grid_thw"][0].tolist()                 # (t, h, w) in 14-px patches -> the resized picture's size
    return txt, (int(g[2]) * 14, int(g[1]) * 14)

def build_inputs_text(image, text):                    # K01's message shape with our own text (facts + question)
    m = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text}]}]
    t = processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
    ii, vi = process_vision_info(m)
    return processor(text=[t], images=ii, videos=vi, padding=True, return_tensors="pt").to(model.device)

def parse_bbox(txt):
    m = re.search(r"bbox_2d\D*(-?\d+\.?\d*)\D+(-?\d+\.?\d*)\D+(-?\d+\.?\d*)\D+(-?\d+\.?\d*)", txt)
    nums = [float(x) for x in m.groups()] if m else [float(x) for x in re.findall(r"-?\d+\.?\d*", txt)[:4]]
    if len(nums) != 4 or nums[2] <= nums[0] or nums[3] <= nums[1]:
        return None
    return nums

def crop_box(box, resized, size):
    (tw, th), (W, H) = resized, size
    x1, y1, x2, y2 = box[0] * W / tw, box[1] * H / th, box[2] * W / tw, box[3] * H / th
    bw, bh = x2 - x1, y2 - y1
    x1, x2, y1, y2 = x1 - 0.25 * bw, x2 + 0.25 * bw, y1 - 0.25 * bh, y2 + 0.25 * bh
    mn = 0.25 * min(W, H)
    if x2 - x1 < mn: c = (x1 + x2) / 2; x1, x2 = c - mn / 2, c + mn / 2
    if y2 - y1 < mn: c = (y1 + y2) / 2; y1, y2 = c - mn / 2, c + mn / 2
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    return [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))] if x2 - x1 >= 8 and y2 - y1 >= 8 else None

def parse_subqs(txt):
    out = []
    for l in txt.splitlines():
        l = re.sub(r"^\s*(\d+[\.\)]|[-*•])\s*", "", l).strip()
        if len(l) > 3:
            out.append(l)
    return out[:3]

def _bad(t):
    t = str(t).strip(); return (not t) or set(t) <= {"!"}

def actions_for(img, q):
    rec = {}
    # look closer
    gtxt, resized = free_text(img, G_PROMPT.format(q=q), 128)
    box = parse_bbox(gtxt); cb = crop_box(box, resized, img.size) if box else None
    rec.update({"bbox_text": gtxt[:300], "bbox": box, "crop": cb, "resized": list(resized)})
    if cb:
        crop = img.crop(tuple(cb))
        a, mlp, _, _ = generate_answer(build_inputs(crop, q), max_new_tokens=K.MAX_NEW_TOKENS)
        py, _, _ = selfprompt_yes_prob(img, q, a)
        rec.update({"a_zoom": a, "zoom_mean_logp": mlp, "zoom_p_yes": py})
    else:
        rec.update({"a_zoom": None, "zoom_mean_logp": None, "zoom_p_yes": None})
    # sub-questions
    stxt, _ = free_text(img, S_PROMPT.format(q=q), 64)
    subqs = parse_subqs(stxt)
    sub_ans = [generate_answer(build_inputs(img, sq), max_new_tokens=K.MAX_NEW_TOKENS)[0] for sq in subqs]
    facts = " ".join(f"{sq} {sa}." for sq, sa in zip(subqs, sub_ans))
    text = f"{_SHORT}\nFacts: {facts}\nQuestion: {q}" if subqs else f"{_SHORT}\nQuestion: {q}"
    a, mlp, _, _ = generate_answer(build_inputs_text(img, text), max_new_tokens=K.MAX_NEW_TOKENS)
    py, _, _ = selfprompt_yes_prob(img, q, a)
    rec.update({"subq_text": stxt[:300], "subqs": subqs, "sub_answers": sub_ans, "a_sub": a,
                "sub_mean_logp": mlp, "sub_p_yes": py})
    return rec

AF = f"{OUT}/k13_actions.jsonl"
_prev = sorted(glob.glob("/kaggle/input/**/k13_actions.jsonl", recursive=True))
if _prev and not os.path.exists(AF):                    # resume a partial run attached as input
    _ok = []
    for _l in open(_prev[0]):
        try: _ok.append(json.loads(_l))
        except Exception: pass
    with open(AF, "w") as _fh:
        for _r in _ok: _fh.write(json.dumps(_r) + "\n")
    print("RESUMED", len(_ok), "items from", _prev[0])
adone = {json.loads(l)["item"] for l in open(AF)} if os.path.exists(AF) else set()
t1 = time.perf_counter(); n_fp32 = 0
for n, i in enumerate(K.ITEMS, start=1):
    if i in adone:
        continue
    if (time.time() - T0) / 3600 > K.GEN_TIME_GUARD_H:
        print(f"TIME_GUARD: stopping at item {i}"); break
    ex = ds[i]; img, q = ex["image"].convert("RGB"), ex["question"]
    used32 = False
    try:
        rec = actions_for(img, q)
        if any(_bad(rec.get(k)) for k in ("a_sub",)) or (rec["a_zoom"] is not None and _bad(rec["a_zoom"])):
            raise FloatingPointError("garbage answer")
    except FloatingPointError as e:
        print(f"NONFINITE item {i}: {e} -> fp32", flush=True)
        with fp32_mode():
            rec = actions_for(img, q)
        used32 = True; n_fp32 += 1
    rec.update({"item": i, "question": q, "refs": [str(x) for x in parse_refs(ex["direct_answers"])], "fp32": used32})
    with open(AF, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    if n % 25 == 0:
        print(f"actions {n}/{len(K.ITEMS)}  {(time.perf_counter() - t1) / 60:.1f} min", flush=True)
recs = [json.loads(l) for l in open(AF)]
assert sorted(r["item"] for r in recs) == sorted(K.ITEMS), "incomplete: attach the output and run again"
nz = sum(r["a_zoom"] is not None for r in recs)
print(f"ACTIONS_DONE {len(recs)} | zoom answers {nz} (no box read: {len(recs) - nz}) | mean sub-questions "
      f"{np.mean([len(r['subqs']) for r in recs]):.2f} | fp32 redone {n_fp32}")
del model; gc.collect(); torch.cuda.empty_cache()
'''

JUDGE13 = B.JUDGE[:B.JUDGE.index("cand, seen = [], set()")] + r'''
lave = LaveFT5Local()
ent, key = [], []
for r in recs:
    for act in ("a_zoom", "a_sub"):
        if r.get(act):
            ent.append((r[act], r["refs"], r["question"])); key.append((r["item"], act, r[act]))
sc, raw = judge_entries(lave, ent)
kj = [{"item": i, "action": a, "answer": t, "score": s, "raw": w, "unexpected": w not in ("1", "2", "3")}
      for (i, a, t), s, w in zip(key, sc, raw)]
json.dump(kj, open(f"{OUT}/k13_judge.json", "w"), indent=0)
print(f"K13_JUDGE_DONE {len(kj)} answers judged | unexpected {sum(x['unexpected'] for x in kj)} | "
      f"zoom right {np.mean([x['score'] >= 0.5 for x in kj if x['action'] == 'a_zoom']):.3f} | "
      f"sub right {np.mean([x['score'] >= 0.5 for x in kj if x['action'] == 'a_sub']):.3f}")
del lave; gc.collect(); torch.cuda.empty_cache()
'''


def build(lave_dir):
    base = B.k06b_cells(lave_dir)
    files = B.code_files(lave_dir)
    emb, hashes = B.embed_cell(files, OUT_NAME, 'print("K13 look-closer and sub-question actions (7B, clean images)")')
    out = [md(f"""
# K13 — acting on the kind of doubt: look closer and ask sub-questions (7B, val questions 600–1144)

**Why.** "Try again" (asking the same question again) changed no answers. K13 tests two actions that change what the
model sees or knows: **look closer** (crop the region the model says matters, ask again) and **sub-questions** (ask
simpler questions about visual details, then answer with those facts). Rules fixed before the run:
`docs/E_SERIES_PREDECLARATION.md`, E12. Nothing is fitted here.

**Run settings.** Accelerator **GPU T4 x2**, **Internet on**, **Add Input → dataset `beebojr/aokvqa-val`**. No token.
**Save Version → Save & Run All (Commit)**. Expected ≈ 3–4 h *(est.)*. If it stops, attach this notebook's output as
input and run again: it continues where it stopped.

**Markers:** `EMBED_OK`, `QWEN_OK fp16`, `SMOKE_OK`, `actions …/545`, `ACTIONS_DONE`, `K13_JUDGE_DONE`, `{MARKER}`.
Send back `{OUT_NAME}.zip`.

Built by `notebooks/build_k13_actions_notebook.py` from K06b's cells and K07's helpers.
""")]
    keep = 0
    for c in base:
        s = src(c)
        if c["cell_type"] == "code" and "nvidia-smi" in s:
            out.append(c)
        elif 'print("EMBED_OK' in s:
            out.append(emb)
        elif "MODEL_ID = " in s:
            s = subst(s, MODEL_7B, B.GUARD + MODEL_7B)
            s = subst(s, '    if mode == "fp16":\n', '    if mode == "fp32":\n        return Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=torch.float32, **kw).eval()\n    if mode == "fp16":\n')
            out += [with_src(c, s), md(B.FP32_MD), code(B.FP32_CELL)]
        elif c["cell_type"] == "code" and s.startswith("def smoke():"):
            out.append(c); keep += 1
    assert keep == 1
    out += [md("## Actions: look closer and sub-questions (checkpoint every item)"), code(HELPERS + ACTIONS),
            md("## LAVE judge for the new answers (official code, K07's batching and parsing)"), code(JUDGE13),
            B.bundle(OUT_NAME, MARKER)]
    joined = "\n".join(src(c) for c in out if c["cell_type"] == "code")
    assert "K06b_outputs" not in joined and joined.count("ACTIONS_DONE") == 1 and "FiniteGuard" in joined
    order = [find(out, "SMOKE_OK"), find(out, "ACTIONS_DONE"), find(out, "K13_JUDGE_DONE"), find(out, MARKER)]
    assert order == sorted(order), order
    return out, hashes


if __name__ == "__main__":
    lave = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else B.K6.LAVE_DEFAULT
    cells, hashes = build(lave)
    B.write(cells, ROOT / "notebooks" / "K13_actions_kaggle.ipynb")
