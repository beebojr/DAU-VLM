"""Build the K14 notebooks: the cause-aware confirmation run (pre-declared: docs/K14_CAUSE_AWARE_PREDECLARATION.md).

  python notebooks/build_k14_cause_notebooks.py [LAVE_DIR] [--stage 1|2|all]

Each notebook is K12's pipeline (K06b cells + K07 extras + numerics guard, 7B, the 545 fresh A-OKVQA train questions),
with every picture passed through EDIT_IMG(image, item) before generation, the noisy views, s1 and s2:
  * "shown" variants (what the user's first photo looks like): K09's exact edits, stress_images.degrade;
  * "retake" variants (what a second photo returns): milder edits from quality_v2.edit (blur_05, occ_025_rand, dark_060_3).
Shown variants also save picture-quality features of the clean and the edited picture (k14_quality.csv) for the
frozen damage detectors. Stage 1 = blur + blur05 (primary); stage 2 = the other four.
LAVE_DIR must hold the same judge files K12 embedded (their sha256 are checked against K12_EMBED below).
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "notebooks"))
import build_k07_k08_notebooks as B  # noqa: E402
import build_k12_fresh_notebook as K12  # noqa: E402

md, code, src, with_src, subst, find = B.md, B.code, B.src, B.with_src, B.subst, B.find
MODEL_7B = K12.MODEL_7B

# variant -> (role, edit expression on (_im, _it), plain description, stage)
VARIANTS = {
    "blur": ("shown", 'degrade(_im, "blur", _it)', "Gaussian blur, radius 2% of the shorter side (K09)", 1),
    "blur05": ("retake", 'qedit(_im, "blur_05", _it)', "retake of a blurred photo: blur radius 0.5% of the shorter side", 1),
    "occlude": ("shown", 'degrade(_im, "occlude", _it)', "grey square, half the shorter side (K09)", 2),
    "occ025": ("retake", 'qedit(_im, "occ_025_rand", _it)', "retake of an occluded photo: square 25% of the shorter side", 2),
    "lowlight": ("shown", 'degrade(_im, "lowlight", _it)', "pixels x 0.25 + noise sd 6 (K09)", 2),
    "dark060": ("retake", 'qedit(_im, "dark_060_3", _it)', "retake of a dark photo: pixels x 0.60 + noise sd 3", 2),
}
# sha256 of the files K12 embedded; K14 must embed byte-identical copies so the pipeline and the judge are K12's.
K12_EMBED = {
    "code/signals.py": "01e042e2e43096a7", "code/vse.py": "1f46d10730825c2d", "code/nli.py": "8527b1b9065d2ed9",
    "code/k06_vse_rep.py": "158200316ddbf082", "code/decision_policy.py": "80762172dd561f6d",
    "lave/lave.py": "5b85484e2f9ea375", "lave/lave_ft5.py": "6e09a841971a05fa",
    "lave/data/lave_demos.json": "80f68aee0a5e53f2", "lave/data/lave_demos_binary.json": "d69c618e917c1d0e",
}

QUALITY = '''
# K14: picture-quality features for the frozen damage detectors (CPU; clean and shown picture of each question)
import csv as _csv
from quality_v2 import features as _qf, FEATURES as _QF
_rows = []
for _i in K.ITEMS:
    _im = ds[_i]["image"].convert("RGB")
    for _tag, _x in (("clean", _im), ("shown", EDIT_IMG(_im, _i))):
        _rows.append({"item": _i, "tag": _tag, **_qf(_x)})
with open(f"{OUT}/k14_quality.csv", "w", newline="") as _fh:
    _w = _csv.DictWriter(_fh, fieldnames=["item", "tag", *_QF]); _w.writeheader(); _w.writerows(_rows)
assert len(_rows) == 2 * len(K.ITEMS)
print("QUALITY_DONE", len(_rows))
'''


def build(variant, lave_dir):
    role, expr, what, stage = VARIANTS[variant]
    out_name, ans = f"K14_{variant}_outputs", f"k14_{variant}_answers.jsonl"
    marker = f"K14_{variant.upper()}_COMPLETE"
    base = B.k06b_cells(lave_dir)
    files = B.code_files(lave_dir)
    files["code/stress_images.py"] = ROOT / "code" / "stress_images.py"
    files["code/quality_v2.py"] = ROOT / "code" / "quality_v2.py"
    emb, hashes = B.embed_cell(files, out_name,
                               f'VARIANT, ROLE = "{variant}", "{role}"\n'
                               "from stress_images import degrade\n"
                               "from quality_v2 import edit as qedit\n"
                               f"def EDIT_IMG(_im, _it):\n    return {expr}\n"
                               'print("K14 variant", VARIANT, "| role", ROLE)')
    for k, h in K12_EMBED.items():
        assert hashes[k].startswith(h), f"{k} differs from K12's embedded copy: STOP"
    out = []
    for c in base:
        s = src(c)
        if s.startswith("# K06b — paper-faithful VSE replication"):
            c = md(f"""
# K14 ({variant}) — cause-aware confirmation, {role} pictures: {what}

**Why.** The A-pilot showed that asking for a new photo when the picture looks damaged adds right answers and keeps the
wrong share under 20%, but it assumed the new photo is perfect. K14 tests it on the 545 fresh questions (K12's) with
imperfect retakes. Rules were written before this notebook (`docs/K14_CAUSE_AWARE_PREDECLARATION.md`). Stage {stage}.
Nothing is fitted here; the decision is computed afterwards on a computer by `code/k14_eval.py`.

**Run settings.** Accelerator **GPU T4 x2**, **Internet on** (downloads the A-OKVQA train split, about 1 GB). No input
dataset. **Save Version → Save & Run All (Commit)**. Expected ≈ 4–5 h *(est., as K12)*. If it stops, attach this
notebook's output as input and run again: it continues where it stopped.

**Markers:** `EMBED_OK`, `K14 variant {variant}`, `FRESH_ITEMS 545`, `QWEN_OK fp16`, `SMOKE_OK`, `ckpt …/545`, `GEN_DONE`,
`NUMERIC_CHECK`, `EXTRAS_DONE`, `JUDGE_DONE`, `RETRY_JUDGE_DONE`, `NLI_DONE`, {"`QUALITY_DONE`, " if role == "shown" else ""}`{marker}`.
The VSE verdict printed near the end is not used. Send back `{out_name}.zip`.

Built by `notebooks/build_k14_cause_notebooks.py` from K12's route (K06b cells) plus K09's image edit.
""")
        elif 'print("EMBED_OK' in s:
            c = emb
        elif "MODEL_ID = " in s:
            s = subst(s, MODEL_7B, B.GUARD + MODEL_7B)
            s = subst(s, '    if mode == "fp16":\n', '    if mode == "fp32":\n        return Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=torch.float32, **kw).eval()\n    if mode == "fp16":\n')
            s = subst(s, "out = model.generate(**inp, max_new_tokens=K.MAX_NEW_TOKENS, **kw)",
                      "out = model.generate(**inp, max_new_tokens=K.MAX_NEW_TOKENS, logits_processor=LogitsProcessorList([FiniteGuard()]), **kw)")
            s = subst(s, K12.DS_OLD, K12.DS_NEW)
            s = s.replace("k06b_answers.jsonl", ans)
            out += [with_src(c, s), md(B.FP32_MD), code(B.FP32_CELL)]
            continue
        elif "GEN_DONE" in s:
            s = subst(s, "\nif not REUSE:\n    del model; gc.collect(); torch.cuda.empty_cache()", "")
            s = s.replace("k06b_answers.jsonl", ans)
            ck = f'CKPT = f"{{OUT}}/{ans}"'
            assert s.count(ck) == 1
            s = s.replace(ck, ck + "\n# RESUME: continue from a partial run of the same variant attached as input.\n"
                          "FORCE_FP32 = set()\n"
                          f'_prev8 = sorted(glob.glob("/kaggle/input/**/{ans}", recursive=True))\n'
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
                      'ex = ds[i]; img, q = EDIT_IMG(ex["image"], i), ex["question"]   # K14: the edited picture')
            s = subst(s, B.GEN_REC_OLD, B.GEN_REC_NEW.replace(
                '"fp32": used32}', '"fp32": used32, "split": "train", "variant": VARIANT}'))
            s = subst(s, "GEN_MIN = (time.time() - T0) / 60", B.GEN_CHECK + "GEN_MIN = (time.time() - T0) / 60")
            c = with_src(c, s)
        elif "JUDGE_DONE" in s and "LaveFT5Local" in s:
            ex = B.EXTRAS.replace("import torch.nn.functional as F", "import torch.nn.functional as F, math", 1)
            ex = subst(ex, '_prevx = sorted(glob.glob("/kaggle/input/**/decision_extras.jsonl", recursive=True))',
                       '_prevx = [f for f in sorted(glob.glob("/kaggle/input/**/decision_extras.jsonl", recursive=True))\n'
                       f'          if os.path.exists(os.path.join(os.path.dirname(f), "{ans}"))]   # same variant only')
            ext_new = B.EXT_NEW.replace('ex["image"]', "_img")
            assert ext_new.count("_img") == 2
            ex = subst(ex, B.EXT_OLD, '    _img = EDIT_IMG(ex["image"], r["item"])         # K14: the edited picture\n' + ext_new)
            ex = subst(ex, '"yes_logit": yl, "no_logit": nl}', '"yes_logit": yl, "no_logit": nl, "fp32": used32}')
            ex = subst(ex, 'n_mis = sum(not x["regen_match"] for x in xrows)',
                       'n_mis = sum(not x["regen_match"] for x in xrows)\nprint("EXTRAS_FP32", sum(bool(x.get("fp32")) for x in xrows), "items redone in fp32")')
            out += [md(B.EXTRAS_MD), code(ex)]
            out.append(with_src(c, s.replace("K06b_outputs", out_name)))
            out += [md(B.JUDGE_MD), code('A0_JUDGE = f"{OUT}/k06_judge.json"\n' + B.JUDGE)]
            continue
        elif "K06_COMPLETE" in s:
            if role == "shown":
                out += [md("**Picture-quality features** of the clean and shown picture of every question, for the damage "
                           "detectors frozen before this run (`results/innovation/frozen_detector*.json`)."), code(QUALITY)]
            c = B.bundle(out_name, marker)
        else:
            s2 = s.replace("K06b_outputs", out_name).replace("k06b_answers.jsonl", ans)
            c = with_src(c, s2) if c["cell_type"] == "code" else c
        out.append(c)
    joined = "\n".join(src(c) for c in out if c["cell_type"] == "code")
    assert "K06b_outputs" not in joined and "k06b_answers" not in joined and "aokvqa_val" not in joined
    assert joined.count('EDIT_IMG(ex["image"]') == 2, "generation and extras must both use the edited picture"
    assert joined.count("FRESH_ITEMS") == 1 and "FiniteGuard()" in joined
    assert joined.count("EXTRAS_DONE") == 1 and joined.count("RETRY_JUDGE_DONE") == 1
    assert joined.count("QUALITY_DONE") == (1 if role == "shown" else 0)
    order = [find(out, "FRESH_ITEMS"), find(out, "GEN_DONE"), find(out, "EXTRAS_DONE"), find(out, "RETRY_JUDGE_DONE"),
             find(out, "NLI_DONE"), find(out, marker)]
    assert order == sorted(order), order
    return out, hashes


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    stage = next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("--stage=")), "all")
    lave = pathlib.Path(args[0]) if args else B.K6.LAVE_DEFAULT
    for v, (_, _, _, st) in VARIANTS.items():
        if stage != "all" and str(st) != stage:
            continue
        cells, hashes = build(v, lave)
        B.write(cells, ROOT / "notebooks" / f"K14_{v}_kaggle.ipynb")
    for k, h in sorted(hashes.items()):
        print(f"  {h[:16]}  {k}")
