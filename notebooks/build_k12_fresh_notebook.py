"""Build K12: the fresh confirmatory run (pre-declared: docs/E_SERIES_PREDECLARATION.md, E11, 4 Nov 2026).

K09's pipeline (K06b cells + K07 extras + numerics guard, 7B) with:
  * clean images (no degrade);
  * 545 questions drawn once from the A-OKVQA TRAIN split (HuggingFaceM4/A-OKVQA), never used by this project:
    np.random.default_rng(20261104).choice(len(train), 545, replace=False), sorted;
  * outputs in K12_outputs/ (k12_answers.jsonl, k06_rows.jsonl, decision_extras.jsonl, retry_judge.json, k06_judge.json),
    read by code/innov_eval4.py with run_decision.load_d02. Nothing is fitted in the notebook.

  python notebooks/build_k12_fresh_notebook.py [LAVE_DIR]
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "notebooks"))
import build_k07_k08_notebooks as B  # noqa: E402

md, code, src, with_src, subst, find = B.md, B.code, B.src, B.with_src, B.subst, B.find
MODEL_7B = 'MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"'
OUT_NAME, ANS = "K12_outputs", "k12_answers.jsonl"
MARKER = "K12_COMPLETE"
DS_OLD = ('cands = sorted(glob.glob("/kaggle/input/**/aokvqa_val", recursive=True))\n'
          'assert cands, "add the dataset beebojr/aokvqa-val as an input (Add Input -> Datasets)"\n'
          'ds = load_from_disk(cands[0]); print("dataset:", cands[0], len(ds)); assert len(ds) == 1145, len(ds)\n')
DS_NEW = ('# K12: the fresh confirmatory set = A-OKVQA TRAIN split, never used by this project (E11)\n'
          'from datasets import load_dataset\n'
          'ds = load_dataset("HuggingFaceM4/A-OKVQA", split="train")\n'
          'print("dataset: HuggingFaceM4/A-OKVQA train", len(ds), "| columns", ds.column_names)\n'
          'assert {"image", "question", "direct_answers"} <= set(ds.column_names), "unexpected columns: STOP and report"\n'
          'FRESH = sorted(int(x) for x in np.random.default_rng(20261104).choice(len(ds), 545, replace=False))\n'
          'K.ITEMS = FRESH; K.SMOKE = FRESH[:5]                  # smoke test on the first five fresh items (only checks the model runs)\n'
          'import hashlib as _h\n'
          'print("FRESH_ITEMS", len(FRESH), FRESH[:5], "... sha256", _h.sha256(str(FRESH).encode()).hexdigest()[:16])\n')


def build(lave_dir):
    base = B.k06b_cells(lave_dir)
    files = B.code_files(lave_dir)
    emb, hashes = B.embed_cell(files, OUT_NAME, 'print("K12 fresh confirmatory run (clean images, 7B)")')
    out = []
    for c in base:
        s = src(c)
        if s.startswith("# K06b — paper-faithful VSE replication"):
            c = md(f"""
# K12 — fresh confirmatory run: 545 never-used A-OKVQA questions, 7B, clean images

**Why.** Every E-series claim so far was tested on the same 273 questions, so some "wins" could be luck. K12 runs the
unchanged 7B pipeline once on 545 questions drawn from the A-OKVQA **train** split, which this project never used.
All decision rules were frozen beforehand (`results/innovation/frozen_policies.json`) and are applied once, with no
refitting (`docs/E_SERIES_PREDECLARATION.md`, E11).

**Run settings.** Accelerator **GPU T4 x2**, **Internet on** (it downloads the A-OKVQA train split from Hugging Face,
about 1 GB). No input dataset is needed. **Save Version → Save & Run All (Commit)**. Expected ≈ 4–5 h *(est.)*. If it
stops, attach this notebook's output as input and run again: it continues where it stopped.

**Markers:** `EMBED_OK`, `FRESH_ITEMS 545`, `QWEN_OK fp16`, `SMOKE_OK`, `ckpt …/545`, `GEN_DONE`, `NUMERIC_CHECK`,
`EXTRAS_DONE`, `JUDGE_DONE`, `RETRY_JUDGE_DONE`, `NLI_DONE`, `{MARKER}`. The VSE verdict printed near the end is not
used. Send back `{OUT_NAME}.zip`.

Built by `notebooks/build_k12_fresh_notebook.py` from K06b's cells (same route as K09, without the image edits).
""")
        elif 'print("EMBED_OK' in s:
            c = emb
        elif "MODEL_ID = " in s:
            s = subst(s, MODEL_7B, B.GUARD + MODEL_7B)
            s = subst(s, '    if mode == "fp16":\n', '    if mode == "fp32":\n        return Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=torch.float32, **kw).eval()\n    if mode == "fp16":\n')
            s = subst(s, "out = model.generate(**inp, max_new_tokens=K.MAX_NEW_TOKENS, **kw)",
                      "out = model.generate(**inp, max_new_tokens=K.MAX_NEW_TOKENS, logits_processor=LogitsProcessorList([FiniteGuard()]), **kw)")
            s = subst(s, DS_OLD, DS_NEW)
            s = s.replace("k06b_answers.jsonl", ANS)
            out += [with_src(c, s), md(B.FP32_MD), code(B.FP32_CELL)]
            continue
        elif "GEN_DONE" in s:
            s = subst(s, "\nif not REUSE:\n    del model; gc.collect(); torch.cuda.empty_cache()", "")
            s = s.replace("k06b_answers.jsonl", ANS)
            ck = f'CKPT = f"{{OUT}}/{ANS}"'
            assert s.count(ck) == 1
            s = s.replace(ck, ck + "\n# RESUME: continue from a partial K12 run attached as input.\n"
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
            s = subst(s, B.GEN_REC_OLD, B.GEN_REC_NEW.replace('"fp32": used32}', '"fp32": used32, "split": "train"}'))
            s = subst(s, "GEN_MIN = (time.time() - T0) / 60", B.GEN_CHECK + "GEN_MIN = (time.time() - T0) / 60")
            c = with_src(c, s)
        elif "JUDGE_DONE" in s and "LaveFT5Local" in s:
            ex = B.EXTRAS.replace("import torch.nn.functional as F", "import torch.nn.functional as F, math", 1)
            ex = subst(ex, '_prevx = sorted(glob.glob("/kaggle/input/**/decision_extras.jsonl", recursive=True))',
                       '_prevx = [f for f in sorted(glob.glob("/kaggle/input/**/decision_extras.jsonl", recursive=True))\n'
                       f'          if os.path.exists(os.path.join(os.path.dirname(f), "{ANS}"))]   # K12 outputs only')
            ex = subst(ex, B.EXT_OLD, B.EXT_NEW)
            ex = subst(ex, '"yes_logit": yl, "no_logit": nl}', '"yes_logit": yl, "no_logit": nl, "fp32": used32}')
            out += [md(B.EXTRAS_MD), code(ex)]
            out.append(with_src(c, s.replace("K06b_outputs", OUT_NAME)))
            out += [md(B.JUDGE_MD), code('A0_JUDGE = f"{OUT}/k06_judge.json"\n' + B.JUDGE)]
            continue
        elif "K06_COMPLETE" in s:
            c = B.bundle(OUT_NAME, MARKER)
        else:
            s2 = s.replace("K06b_outputs", OUT_NAME).replace("k06b_answers.jsonl", ANS)
            c = with_src(c, s2) if c["cell_type"] == "code" else c
        out.append(c)
    joined = "\n".join(src(c) for c in out if c["cell_type"] == "code")
    assert "K06b_outputs" not in joined and "k06b_answers" not in joined and "aokvqa_val" not in joined
    assert "degrade(" not in joined and joined.count("FRESH_ITEMS") == 1 and "FiniteGuard()" in joined
    assert joined.count("EXTRAS_DONE") == 1 and joined.count("RETRY_JUDGE_DONE") == 1
    order = [find(out, "FRESH_ITEMS"), find(out, "GEN_DONE"), find(out, "EXTRAS_DONE"), find(out, "RETRY_JUDGE_DONE"), find(out, "NLI_DONE")]
    assert order == sorted(order), order
    return out, hashes


if __name__ == "__main__":
    lave = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else B.K6.LAVE_DEFAULT
    cells, hashes = build(lave)
    B.write(cells, ROOT / "notebooks" / "K12_fresh_confirmatory_kaggle.ipynb")
