"""Build notebooks/K16_vizwiz_kaggle.ipynb: the decision rule on real photos (docs/K16_VIZWIZ_PREDECLARATION.md).

  python notebooks/build_k16_vizwiz_notebook.py [LAVE_DIR]

K12's pipeline (K06b cells + K07 extras + numerics guard, 7B), built from K14's route with two changes only:
  * the dataset: lmms-lab/VizWiz-VQA val, 545 questions drawn with default_rng(20261107); every photo is shrunk to a
    longer side of at most 640 px (COCO size) when it is read, so every use of the photo sees the same picture;
  * three extra cells: the answerability pass (K15's prompt), picture-quality features, and the VizWiz labels.
LAVE_DIR must hold the judge files K12 embedded (sha256 checked).
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "notebooks"))
import build_k07_k08_notebooks as B  # noqa: E402
import build_k12_fresh_notebook as K12  # noqa: E402
import build_k14_cause_notebooks as K14  # noqa: E402
import build_k15_answerability_notebook as K15  # noqa: E402

md, code, src, with_src, subst, find = B.md, B.code, B.src, B.with_src, B.subst, B.find
OUT_NAME, ANS, MARKER = "K16_vizwiz_outputs", "k16_vizwiz_answers.jsonl", "K16_VIZWIZ_COMPLETE"
SEED, N, MAX_SIDE = 20261107, 545, 640

DS_NEW = f'''# K16: VizWiz-VQA val (real photos taken by blind users), never used by this project
from datasets import load_dataset
from PIL import Image as _PILImage
_vw = load_dataset("lmms-lab/VizWiz-VQA", split="val")
print("dataset: lmms-lab/VizWiz-VQA val", len(_vw), "| columns", _vw.column_names)
assert {{"image", "question", "answers", "category"}} <= set(_vw.column_names), "unexpected columns: STOP and report"
assert len(_vw) == 4319, f"expected 4,319 val questions, found {{len(_vw)}}: STOP and report"

def _shrink(im):                                      # K16: longer side at most {MAX_SIDE} px (COCO size), Lanczos
    im = im.convert("RGB"); w, h = im.size; m = max(w, h)
    if m <= {MAX_SIDE}:
        return im
    s = {MAX_SIDE} / m
    return im.resize((max(1, round(w * s)), max(1, round(h * s))), _PILImage.LANCZOS)

class _VizWiz:                                        # gives every cell the same fields as A-OKVQA, photo already shrunk
    column_names = ["image", "question", "direct_answers", "category", "question_id"]
    def __init__(self, d): self.d = d
    def __len__(self): return len(self.d)
    def __getitem__(self, i):
        ex = self.d[int(i)]
        return {{"image": _shrink(ex["image"]), "question": ex["question"], "direct_answers": list(ex["answers"]),
                "category": ex["category"], "question_id": ex["question_id"]}}

ds = _VizWiz(_vw)
FRESH = sorted(int(x) for x in np.random.default_rng({SEED}).choice(len(_vw), {N}, replace=False))
K.ITEMS = FRESH; K.SMOKE = FRESH[:5]                  # smoke test on the first five sampled questions
import hashlib as _h
print("FRESH_ITEMS", len(FRESH), FRESH[:5], "... sha256", _h.sha256(str(FRESH).encode()).hexdigest()[:16])
'''

ANSWERABILITY = '''
# K16: Proposal C's answerability signal (K15's exact prompt and yes/no token sets), one pass per photo
if "model" not in globals():
    model = load_qwen("fp16"); print("QWEN_OK fp16 (for answerability)")
PROMPT_Q = %s
_tok = processor.tokenizer
def _ids(ws):
    o = {_tok.convert_tokens_to_ids(w) for w in ws}
    return {i for i in o if i is not None and i != _tok.unk_token_id}
_YES, _NO = _ids(["yes", " yes", "Yes", " Yes"]), _ids(["no", " no", "No", " No"])
assert _YES and _NO, "yes/no not single tokens - STOP"

@torch.no_grad()
def answerability(image, question):
    m = [{"role": "user", "content": [{"type": "image", "image": image},
                                      {"type": "text", "text": PROMPT_Q.format(question=question)}]}]
    text = processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
    ii, vi = process_vision_info(m)
    inp = processor(text=[text], images=ii, videos=vi, padding=True, return_tensors="pt").to(model.device)
    lg = model(**inp).logits[0, -1].float()
    if not bool(torch.isfinite(lg).all()):
        return None
    p = torch.softmax(lg, dim=-1)
    py = sum(p[i].item() for i in _YES); pn = sum(p[i].item() for i in _NO)
    return py / (py + pn + 1e-12)

QF = f"{OUT}/k16_answerability.csv"
_qrows = []
for _n, _i in enumerate(K.ITEMS, start=1):
    _ex = ds[_i]
    _qrows.append({"item": _i, "q": answerability(_ex["image"], _ex["question"])})
    if _n %% 100 == 0: print(f"answerability {_n}/{len(K.ITEMS)}", flush=True)
import csv as _csv
with open(QF, "w", newline="") as _fh:
    _w = _csv.DictWriter(_fh, fieldnames=["item", "q"]); _w.writeheader(); _w.writerows(_qrows)
print("ANSWERABILITY_DONE", len(_qrows), "| non-finite", sum(r["q"] is None for r in _qrows))
del model; gc.collect(); torch.cuda.empty_cache()
''' % repr(K15.PROMPT)

QUALITY_LABELS = '''
# K16: picture-quality features (for the frozen detector D1) and VizWiz's own labels, per question (CPU)
import csv as _csv
from quality_v2 import features as _qf, FEATURES as _QF
_rows, _lab = [], []
for _i in K.ITEMS:
    _ex = ds[_i]
    _rows.append({"item": _i, "tag": "shown", **_qf(_ex["image"])})
    _a = [str(x).strip().lower() for x in _ex["direct_answers"]]
    _lab.append({"item": _i, "question_id": _ex["question_id"], "category": _ex["category"],
                 "n_unanswerable": sum(x == "unanswerable" for x in _a), "width": _ex["image"].size[0],
                 "height": _ex["image"].size[1]})
with open(f"{OUT}/k16_quality.csv", "w", newline="") as _fh:
    _w = _csv.DictWriter(_fh, fieldnames=["item", "tag", *_QF]); _w.writeheader(); _w.writerows(_rows)
with open(f"{OUT}/k16_labels.csv", "w", newline="") as _fh:
    _w = _csv.DictWriter(_fh, fieldnames=list(_lab[0])); _w.writeheader(); _w.writerows(_lab)
from collections import Counter as _C
print("QUALITY_DONE", len(_rows), "| categories", dict(_C(r["category"] for r in _lab)))
'''


def build(lave_dir):
    base = B.k06b_cells(lave_dir)
    files = B.code_files(lave_dir)
    files["code/stress_images.py"] = ROOT / "code" / "stress_images.py"   # quality_v2 imports it
    files["code/quality_v2.py"] = ROOT / "code" / "quality_v2.py"
    emb, hashes = B.embed_cell(files, OUT_NAME,
                               'VARIANT, ROLE = "vizwiz", "real photos"\n'
                               "def EDIT_IMG(_im, _it):          # K16: no edit; the photo is shrunk when it is read\n"
                               "    return _im\n"
                               'print("K16 VizWiz | photos shrunk to a longer side of at most 640 px")')
    for k, h in K14.K12_EMBED.items():
        assert hashes[k].startswith(h), f"{k} differs from K12's embedded copy: STOP"
    out = []
    for c in base:
        s = src(c)
        if s.startswith("# K06b — paper-faithful VSE replication"):
            c = md(f"""
# K16 — the decision rule on real photos taken by blind users (VizWiz-VQA)

**Why.** Every hard picture so far was made by us. K16 tests the frozen decision rule on real phone photos from
VizWiz-VQA (blurred, dark, badly framed, some unanswerable). Rules were written before this notebook
(`docs/K16_VIZWIZ_PREDECLARATION.md`). Nothing is fitted here; `code/vizwiz_eval.py` reads the outputs afterwards.

**Run settings.** Accelerator **GPU T4 x2**, **Internet on** (downloads the VizWiz-VQA validation split, about
2.1 GB). No input dataset. **Save Version → Save & Run All (Commit)**. Expected ≈ 3–5 h *(est.)*. If it stops,
attach this notebook's output as input and run again: it continues where it stopped.

**Markers:** `EMBED_OK`, `K16 VizWiz`, `FRESH_ITEMS 545`, `QWEN_OK fp16`, `SMOKE_OK`, `ckpt …/545`, `GEN_DONE`,
`NUMERIC_CHECK`, `EXTRAS_DONE`, `ANSWERABILITY_DONE`, `JUDGE_DONE`, `RETRY_JUDGE_DONE`, `NLI_DONE`, `QUALITY_DONE`,
`{MARKER}`. The VSE verdict printed near the end is not used. Send back `{OUT_NAME}.zip`.

Built by `notebooks/build_k16_vizwiz_notebook.py` from K14's route (K12's pipeline).
""")
        elif 'print("EMBED_OK' in s:
            c = emb
        elif "MODEL_ID = " in s:
            s = subst(s, K12.MODEL_7B, B.GUARD + K12.MODEL_7B)
            s = subst(s, '    if mode == "fp16":\n', '    if mode == "fp32":\n        return Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=torch.float32, **kw).eval()\n    if mode == "fp16":\n')
            s = subst(s, "out = model.generate(**inp, max_new_tokens=K.MAX_NEW_TOKENS, **kw)",
                      "out = model.generate(**inp, max_new_tokens=K.MAX_NEW_TOKENS, logits_processor=LogitsProcessorList([FiniteGuard()]), **kw)")
            s = subst(s, K12.DS_OLD, DS_NEW)
            s = s.replace("k06b_answers.jsonl", ANS)
            out += [with_src(c, s), md(B.FP32_MD), code(B.FP32_CELL)]
            continue
        elif "GEN_DONE" in s:
            s = subst(s, "\nif not REUSE:\n    del model; gc.collect(); torch.cuda.empty_cache()", "")
            s = s.replace("k06b_answers.jsonl", ANS)
            ck = f'CKPT = f"{{OUT}}/{ANS}"'
            assert s.count(ck) == 1
            s = s.replace(ck, ck + "\n# RESUME: continue from a partial run attached as input.\n"
                          "FORCE_FP32 = set()\n"
                          f'_prev8 = sorted(glob.glob("/kaggle/input/**/{ANS}", recursive=True))\n'
                          '_prev8 = sorted(_prev8, key=lambda f: -sum(1 for _ in open(f)))\n'
                          'if _prev8 and not os.path.exists(CKPT):\n'
                          '    _ok = []\n'
                          '    for _l in open(_prev8[0]):\n'
                          '        try: _ok.append(json.loads(_l))\n'
                          '        except Exception: pass\n'
                          '    _ok = [r for r in _ok if r["item"] in set(K.ITEMS)]\n'
                          '    with open(CKPT, "w") as _fh:\n'
                          '        for _r in _ok: _fh.write(json.dumps(_r) + "\\n")\n'
                          '    print("RESUMED", len(_ok), "items from", _prev8[0])\n' + B.SUSPECT)
            s = subst(s, B.GEN_OLD, B.GEN_NEW)
            s = subst(s, 'ex = ds[i]; img, q = ex["image"], ex["question"]',
                      'ex = ds[i]; img, q = EDIT_IMG(ex["image"], i), ex["question"]   # K16: the shrunk photo')
            s = subst(s, B.GEN_REC_OLD, B.GEN_REC_NEW.replace(
                '"fp32": used32}', '"fp32": used32, "split": "vizwiz_val", "variant": VARIANT}'))
            s = subst(s, "GEN_MIN = (time.time() - T0) / 60", B.GEN_CHECK + "GEN_MIN = (time.time() - T0) / 60")
            c = with_src(c, s)
        elif "JUDGE_DONE" in s and "LaveFT5Local" in s:
            ex = B.EXTRAS.replace("import torch.nn.functional as F", "import torch.nn.functional as F, math", 1)
            ex = subst(ex, '_prevx = sorted(glob.glob("/kaggle/input/**/decision_extras.jsonl", recursive=True))',
                       '_prevx = [f for f in sorted(glob.glob("/kaggle/input/**/decision_extras.jsonl", recursive=True))\n'
                       f'          if os.path.exists(os.path.join(os.path.dirname(f), "{ANS}"))]   # same run only')
            ext_new = B.EXT_NEW.replace('ex["image"]', "_img")
            assert ext_new.count("_img") == 2
            ex = subst(ex, B.EXT_OLD, '    _img = EDIT_IMG(ex["image"], r["item"])         # K16: the shrunk photo\n' + ext_new)
            ex = subst(ex, '"yes_logit": yl, "no_logit": nl}', '"yes_logit": yl, "no_logit": nl, "fp32": used32}')
            ex = subst(ex, 'n_mis = sum(not x["regen_match"] for x in xrows)',
                       'n_mis = sum(not x["regen_match"] for x in xrows)\nprint("EXTRAS_FP32", sum(bool(x.get("fp32")) for x in xrows), "items redone in fp32")')
            ex = subst(ex, "\ndel model; gc.collect(); torch.cuda.empty_cache()", "\n# K16: Qwen stays loaded for the answerability pass")
            out += [md(B.EXTRAS_MD), code(ex)]
            out += [md("**Answerability** (Proposal C's signal, K15's prompt): one pass per photo, then Qwen is freed."),
                    code(ANSWERABILITY)]
            out.append(with_src(c, s.replace("K06b_outputs", OUT_NAME)))
            out += [md(B.JUDGE_MD), code('A0_JUDGE = f"{OUT}/k06_judge.json"\n' + B.JUDGE)]
            continue
        elif "K06_COMPLETE" in s:
            out += [md("**Picture-quality features** (for the frozen detector D1) and **VizWiz's labels** per question."),
                    code(QUALITY_LABELS)]
            c = B.bundle(OUT_NAME, MARKER)
        else:
            s2 = s.replace("K06b_outputs", OUT_NAME).replace("k06b_answers.jsonl", ANS)
            c = with_src(c, s2) if c["cell_type"] == "code" else c
        out.append(c)
    joined = "\n".join(src(c) for c in out if c["cell_type"] == "code")
    assert "K06b_outputs" not in joined and "k06b_answers" not in joined and "aokvqa_val" not in joined
    assert "A-OKVQA" not in joined.replace("as A-OKVQA", ""), "the A-OKVQA dataset must not be loaded"
    assert joined.count('EDIT_IMG(ex["image"]') == 2 and joined.count("FRESH_ITEMS") == 1 and "FiniteGuard()" in joined
    assert joined.count("EXTRAS_DONE") == 1 and joined.count("RETRY_JUDGE_DONE") == 1
    assert joined.count("ANSWERABILITY_DONE") == 1 and joined.count("QUALITY_DONE") == 1
    assert joined.count("del model; gc.collect(); torch.cuda.empty_cache()") >= 1
    order = [find(out, "FRESH_ITEMS"), find(out, "GEN_DONE"), find(out, "EXTRAS_DONE"), find(out, "ANSWERABILITY_DONE"),
             find(out, "RETRY_JUDGE_DONE"), find(out, "NLI_DONE"), find(out, "QUALITY_DONE"), find(out, MARKER)]
    assert order == sorted(order), order
    return out, hashes


if __name__ == "__main__":
    lave = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else B.K6.LAVE_DEFAULT
    cells, hashes = build(lave)
    B.write(cells, ROOT / "notebooks" / "K16_vizwiz_kaggle.ipynb")
    for k, h in sorted(hashes.items()):
        print(f"  {h[:16]}  {k}")
