"""Build the three K09 stress-test notebooks (pre-declared: docs/K09_STRESS_PREDECLARATION.md, 1 Nov 2026).

  python notebooks/build_k09_stress_notebooks.py [LAVE_DIR]

Each notebook is K08's pipeline (K06b's cells + K07's extras + the numerics guard) with:
  * the 7B model (K06b's, unchanged);
  * only D02's 273 Part-B questions (embedded list);
  * every image passed through code/stress_images.degrade(image, CONDITION, item) before generation, the noisy views,
    s1 and s2 (the smoke test keeps the clean image; it only checks the model runs);
  * outputs in K09_<condition>_outputs/ (k09_<condition>_answers.jsonl, k06_rows.jsonl, decision_extras.jsonl, ...),
    so code/stress_eval.py reads them with run_decision.load_d02.
Resume: a partial run attached as input is continued; the extras resume only from a folder of the same condition.
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "notebooks"))
import build_k07_k08_notebooks as B  # noqa: E402

md, code, src, with_src, subst, find = B.md, B.code, B.src, B.with_src, B.subst, B.find
MODEL_7B = 'MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"'
PART_B = ROOT / "results" / "stress" / "partB_items.json"
WHAT = {"blur": "Gaussian blur, radius 2% of the shorter side (ambiguous)",
        "occlude": "a mid-grey square, half the shorter side, random position (incomplete)",
        "lowlight": "pixels x 0.25 + sensor noise sd 6 (challenging)"}


def build(cond, lave_dir):
    items = json.loads(PART_B.read_text())
    assert len(items) == 273
    out_name, ans_name = f"K09_{cond}_outputs", f"k09_{cond}_answers.jsonl"
    marker = f"K09_{cond.upper()}_COMPLETE"
    base = B.k06b_cells(lave_dir)
    files = B.code_files(lave_dir)
    files["code/stress_images.py"] = ROOT / "code" / "stress_images.py"
    emb, hashes = B.embed_cell(files, out_name,
                               f'CONDITION = "{cond}"\n'
                               f"PART_B = {json.dumps(items)}\n"
                               "K.ITEMS = PART_B                                      # D02's 273 test questions only\n"
                               "from stress_images import degrade\n"
                               'print("K09 condition", CONDITION, "|", len(K.ITEMS), "questions")')
    out = []
    for c in base:
        s = src(c)
        if s.startswith("# K06b — paper-faithful VSE replication"):
            c = md(f"""
# K09 ({cond}) — the 7B pipeline on hard images: {WHAT[cond]}

**Why.** The topic promises evaluation under ambiguous, incomplete or challenging images. K09 asks whether the combined
uncertainty score U, learned on clean images in D02, still separates right from wrong answers when the images are
harder, and whether the answer/abstain rule stays safe (`docs/K09_STRESS_PREDECLARATION.md`, written before any run).
This notebook is K08's pipeline with the 7B model (K06b's settings), run on D02's 273 test questions, with every image
degraded first (`code/stress_images.py`, condition **{cond}**). Nothing is fitted here.

**Run settings.** Accelerator **GPU T4 x2**, **Internet on**, **Add Input → dataset `beebojr/aokvqa-val`**. No token.
**Save Version → Save & Run All (Commit)**. Expected ≈ 2 h *(est.)*. If it stops, attach this notebook's output as
input and run again: it continues where it stopped.

**Markers:** `EMBED_OK`, `K09 condition {cond}`, `QWEN_OK fp16`, `SMOKE_OK`, `ckpt …/273`, `GEN_DONE`, `NUMERIC_CHECK`,
`EXTRAS_DONE`, `JUDGE_DONE`, `RETRY_JUDGE_DONE`, `NLI_DONE`, `{marker}`. The VSE verdict printed near the end says
INCOMPLETE because 273 < 300 questions; that is expected and not used. Send back `{out_name}.zip`.

Built by `notebooks/build_k09_stress_notebooks.py` from K06b's cells.
""")
        elif 'print("EMBED_OK' in s:
            c = emb
        elif "MODEL_ID = " in s:
            s = subst(s, MODEL_7B, B.GUARD + MODEL_7B)
            s = subst(s, '    if mode == "fp16":\n', '    if mode == "fp32":\n        return Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=torch.float32, **kw).eval()\n    if mode == "fp16":\n')
            s = subst(s, "out = model.generate(**inp, max_new_tokens=K.MAX_NEW_TOKENS, **kw)",
                      "out = model.generate(**inp, max_new_tokens=K.MAX_NEW_TOKENS, logits_processor=LogitsProcessorList([FiniteGuard()]), **kw)")
            s = s.replace("k06b_answers.jsonl", ans_name)
            out += [with_src(c, s), md(B.FP32_MD), code(B.FP32_CELL)]
            continue
        elif "GEN_DONE" in s:
            s = subst(s, "\nif not REUSE:\n    del model; gc.collect(); torch.cuda.empty_cache()", "")
            s = s.replace("k06b_answers.jsonl", ans_name)
            ck = f'CKPT = f"{{OUT}}/{ans_name}"'
            assert s.count(ck) == 1
            s = s.replace(ck, ck + "\n# RESUME: continue from a partial run of the same condition attached as input.\n"
                          "FORCE_FP32 = set()\n"
                          f'_prev8 = sorted(glob.glob("/kaggle/input/**/{ans_name}", recursive=True))\n'
                          '_prev8 = sorted(_prev8, key=lambda f: -sum(1 for _ in open(f)))   # the fullest partial wins\n'
                          'if _prev8 and not os.path.exists(CKPT):\n'
                          '    _ok = []\n'
                          '    for _l in open(_prev8[0]):\n'
                          '        try: _ok.append(json.loads(_l))\n'
                          '        except Exception: pass          # a line cut off by a crash is dropped\n'
                          '    _ok = [r for r in _ok if r["item"] in set(K.ITEMS)]\n'
                          '    with open(CKPT, "w") as _fh:\n'
                          '        for _r in _ok: _fh.write(json.dumps(_r) + "\\n")\n'
                          '    print("RESUMED", len(_ok), "items from", _prev8[0])\n' + B.SUSPECT)
            s = subst(s, B.GEN_OLD, B.GEN_NEW)
            s = subst(s, 'ex = ds[i]; img, q = ex["image"], ex["question"]',
                      'ex = ds[i]; img, q = degrade(ex["image"], CONDITION, i), ex["question"]   # K09: the hard image')
            s = subst(s, B.GEN_REC_OLD, B.GEN_REC_NEW.replace('"fp32": used32}', '"fp32": used32, "condition": CONDITION}'))
            s = subst(s, "GEN_MIN = (time.time() - T0) / 60", B.GEN_CHECK + "GEN_MIN = (time.time() - T0) / 60")
            c = with_src(c, s)
        elif "JUDGE_DONE" in s and "LaveFT5Local" in s:
            ex = B.EXTRAS.replace("import torch.nn.functional as F", "import torch.nn.functional as F, math", 1)
            ex = subst(ex, '_prevx = sorted(glob.glob("/kaggle/input/**/decision_extras.jsonl", recursive=True))',
                       '_prevx = [f for f in sorted(glob.glob("/kaggle/input/**/decision_extras.jsonl", recursive=True))\n'
                       f'          if os.path.exists(os.path.join(os.path.dirname(f), "{ans_name}"))]   # same condition only')
            ext_new = B.EXT_NEW.replace('ex["image"]', "_img")
            assert ext_new.count("_img") == 2
            ex = subst(ex, B.EXT_OLD, '    _img = degrade(ex["image"], CONDITION, r["item"])         # K09: the hard image\n' + ext_new)
            ex = subst(ex, '"yes_logit": yl, "no_logit": nl}', '"yes_logit": yl, "no_logit": nl, "fp32": used32}')
            ex = subst(ex, 'n_mis = sum(not x["regen_match"] for x in xrows)',
                       'n_mis = sum(not x["regen_match"] for x in xrows)\nprint("EXTRAS_FP32", sum(bool(x.get("fp32")) for x in xrows), "items redone in fp32")')
            out += [md(B.EXTRAS_MD), code(ex)]
            out.append(with_src(c, s.replace("K06b_outputs", out_name)))
            out += [md(B.JUDGE_MD), code('A0_JUDGE = f"{OUT}/k06_judge.json"\n' + B.JUDGE)]
            continue
        elif "K06_COMPLETE" in s:
            c = B.bundle(out_name, marker)
        else:
            s2 = s.replace("K06b_outputs", out_name).replace("k06b_answers.jsonl", ans_name)
            c = with_src(c, s2) if c["cell_type"] == "code" else c
        out.append(c)
    joined = "\n".join(src(c) for c in out if c["cell_type"] == "code")
    assert "K06b_outputs" not in joined and "k06b_answers" not in joined
    assert joined.count("degrade(ex[\"image\"], CONDITION") == 2, "generation and extras must both use the hard image"
    assert joined.count("EXTRAS_DONE") == 1 and joined.count("RETRY_JUDGE_DONE") == 1 and "FiniteGuard()" in joined
    order = [find(out, "GEN_DONE"), find(out, "EXTRAS_DONE"), find(out, "RETRY_JUDGE_DONE"), find(out, "NLI_DONE")]
    assert order == sorted(order), order
    return out, hashes


if __name__ == "__main__":
    lave = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else B.K6.LAVE_DEFAULT
    for cond in ("blur", "occlude", "lowlight"):
        cells, hashes = build(cond, lave)
        B.write(cells, ROOT / "notebooks" / f"K09_stress_{cond}_kaggle.ipynb")
    for k, h in hashes.items():
        print(f"  {h}  {k}")
