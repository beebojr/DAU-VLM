"""Build the two K22 confirmation notebooks (docs/K22_DAUVLM_V3_PREDECLARATION.md).

K22 collects the same data as K21's TRAIN-new notebook (first answer, 5 samples, one check per candidate, layers
12/16/20 + layer-8 image mean, LAVE for every candidate) for 545 NEW A-OKVQA train-split questions that no earlier run
used: positions 1090-1634 of the K21 permutation (default_rng(20261127), K12 skipped). They are split in two halves so
the two notebooks can run in parallel:
  K22_fresh3a_kaggle.ipynb  the first 273 (sorted item ids)
  K22_fresh3b_kaggle.ipynb  the other 272

It is built from build_k21_notebooks.build_part("train_new") and changes only the part name, the output folder, the
draw and the run markers; everything else (model, prompt, sampling, features, marker, time guards) is K21's code.
The K21 notebooks are not touched (their hashes are checked below).

  python notebooks/build_k22_notebooks.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))
import build_k21_notebooks as B21  # noqa: E402

PARTS = {"fresh3a": "K22_fresh3a_kaggle.ipynb", "fresh3b": "K22_fresh3b_kaggle.ipynb"}
K21_OUT = "/kaggle/working/K21_train_new_outputs"
EST = {"fresh3a": "about 5 h", "fresh3b": "about 5 h"}


def header(part):
    n = 273 if part == "fresh3a" else 272
    return f"""
# K22 ({part}) — DAU-VLM v3 confirmation data: {n} brand-new questions x 7 photo versions

**Why.** DAU-VLM v3 (always retake a damaged photo, keep the best candidate, a self-check that also uses how often
Qwen's sampled answers agree) was designed on the training questions only. These questions were never used by any
run, so they give an honest test. Rules: `docs/K22_DAUVLM_V3_PREDECLARATION.md`, written before this notebook.
**Nothing is fitted here.**

**This notebook:** {n} new A-OKVQA training-split questions (half {part[-1].upper()} of 545) x clear / blur / covered / dark
and the three new-photo versions. For each: Qwen's first answer, 5 sampled answers, one quick check per distinct
answer, and the automatic marker (LAVE). Same code as K21.

**Run settings.** Accelerator **GPU T4 x2**, **Internet on**. No input dataset needed.
**Save Version → Save & Run All (Commit)**. Expected {EST[part]} *(est.)*. The two K22 notebooks are independent:
run them at the same time if Kaggle allows. If one ends with `K22_PARTIAL`, attach **its own** output as input and
run it again.

**Markers:** `EMBED_OK`, `QWEN_OK fp16`, `DATA_OK`, `SMOKE_OK`, `ckpt …`, `FEATURES_DONE`, `JUDGE_DONE`,
`K22_COMPLETE`. Send back the `K22_{part}_outputs` folder **as one zip**.

Built by `notebooks/build_k22_notebooks.py` from `notebooks/build_k21_notebooks.py`.
"""


def src(c):
    return "".join(c["source"]) if isinstance(c["source"], list) else c["source"]


def build(part):
    tmp = "_k22_tmp.ipynb"
    saved = dict(B21.PARTS)
    B21.PARTS["train_new"] = tmp
    try:
        B21.build_part("train_new")
    finally:
        B21.PARTS.clear(); B21.PARTS.update(saved)
    p_tmp = ROOT / "notebooks" / tmp
    nb = json.loads(p_tmp.read_text()); p_tmp.unlink()
    out_dir = f"/kaggle/working/K22_{part}_outputs"
    done = {"header": 0, "part": 0, "splits": 0, "new": 0, "draw": 0, "assert": 0, "complete": 0}
    for i, c in enumerate(nb["cells"]):
        s = src(c)
        if i == 0:
            s = header(part); done["header"] += 1
        if 'PART = EMB["part"]' in s:
            s = s.replace('PART = EMB["part"]', f'PART = "{part}"'); done["part"] += 1
        if 'NEW_SPLITS = ["new"]' in s:
            s = s.replace('NEW_SPLITS = ["new"]', f'NEW_SPLITS = ["{part}"]'); done["splits"] += 1
        if "if int(i) not in K12][:1090]" in s:
            s = s.replace("if int(i) not in K12][:1090]", "if int(i) not in K12][:1635]"); done["new"] += 1
        if 'DRAW = {"new": sorted(NEW[:545]), "fresh2": sorted(NEW[545:1090])}' in s:
            s = s.replace('DRAW = {"new": sorted(NEW[:545]), "fresh2": sorted(NEW[545:1090])}',
                          'F3 = sorted(NEW[1090:1635])                             # K22: the third, never-used block of 545\n'
                          'DRAW = {"new": sorted(NEW[:545]), "fresh2": sorted(NEW[545:1090]), "fresh3a": F3[:273], "fresh3b": F3[273:]}')
            done["draw"] += 1
        if 'assert not (set(DRAW["new"]) & set(DRAW["fresh2"]))' in s:
            s = s.replace('assert not (set(DRAW["new"]) & set(DRAW["fresh2"])) and not ((set(DRAW["new"]) | set(DRAW["fresh2"])) & K12)',
                          'assert not (set(DRAW["new"]) & set(DRAW["fresh2"])) and not ((set(DRAW["new"]) | set(DRAW["fresh2"])) & K12)\n'
                          'assert len(F3) == 545 and not (set(F3) & (set(DRAW["new"]) | set(DRAW["fresh2"]) | K12))\n'
                          'DS["fresh3a"] = DS["fresh3b"] = TRN')
            done["assert"] += 1
        if "K21_COMPLETE" in s:
            s = s.replace("K21_COMPLETE", "K22_COMPLETE").replace("K21_PARTIAL", "K22_PARTIAL"); done["complete"] += 1
        s = s.replace(K21_OUT, out_dir)
        c["source"] = s
    assert all(v == 1 for v in done.values()), done
    text = json.dumps(nb, indent=1, ensure_ascii=False)
    assert K21_OUT not in text and "K21_train_new_outputs" not in text
    out = ROOT / "notebooks" / PARTS[part]
    out.write_text(text)
    size = out.stat().st_size
    assert size < 1_000_000
    print("built", out.name, f"{size / 1e3:.0f} kB", "sha256", hashlib.sha256(out.read_bytes()).hexdigest()[:16])
    return out


K21_HASHES = {"K21_train_k20set_kaggle.ipynb": "12475467649349c9", "K21_train_new_kaggle.ipynb": "b2e0c0f8429d79dd",
              "K21_test_kaggle.ipynb": "7742840414bd094f"}

if __name__ == "__main__":
    for p in (sys.argv[1:] or list(PARTS)):
        build(p)
    for name, h in K21_HASHES.items():
        got = hashlib.sha256((ROOT / "notebooks" / name).read_bytes()).hexdigest()[:16]
        assert got == h, f"{name} changed: {got} != {h}"
    print("K21 notebooks unchanged")
