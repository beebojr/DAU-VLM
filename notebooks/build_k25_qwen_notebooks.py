"""Build the two K25 Qwen confirmation notebooks (docs/K25_DAUVLM_V4_PREDECLARATION.md), derived from build_k22_notebooks.py.

K25 = K22's data collection, unchanged, for the FOURTH never-used block of 545 questions: positions 1635-2179 of the K21
permutation (fresh4a = first 273 sorted ids, fresh4b = the other 272). Only the part names, the output folder, the draw
and the run markers differ from K22.

Original K22 docstring follows.

Build the two K22 confirmation notebooks (docs/K22_DAUVLM_V3_PREDECLARATION.md).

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

PARTS = {"fresh4a": "K25_fresh4a_kaggle.ipynb", "fresh4b": "K25_fresh4b_kaggle.ipynb"}
K21_OUT = "/kaggle/working/K21_train_new_outputs"
EST = {"fresh4a": "about 4.5 h", "fresh4b": "about 4.5 h"}


def header(part):
    n = 273 if part == "fresh4a" else 272
    return f"""
# K25 ({part}) — DAU-VLM v4 confirmation data (Qwen part): {n} brand-new questions x 7 photo versions

**Why.** DAU-VLM v4 (v3 + a second model, Idefics3, as checker of Qwen's answers) was designed on the training
questions only. These 545 questions were never used by any run, so they give an honest test of v4 against v3 and
plain Qwen. Rules: `docs/K25_DAUVLM_V4_PREDECLARATION.md`, written before this notebook. This notebook collects
Qwen's part with **K22's code unchanged**; the checker runs afterwards on these answers (K25 checker notebooks).
**Nothing is fitted here.**

**This notebook:** {n} new A-OKVQA training-split questions (half {part[-1].upper()} of 545) x clear / blur / covered / dark
and the three new-photo versions. For each: Qwen's first answer, 5 sampled answers, one quick check per distinct
answer, and the automatic marker (LAVE). Same code as K21.

**Run settings.** Accelerator **GPU T4 x2**, **Internet on**. No input dataset needed.
**Save Version → Save & Run All (Commit)**. Expected {EST[part]} *(est.)*. The two K22 notebooks are independent:
run them at the same time if Kaggle allows. If one ends with `K25_PARTIAL`, attach **its own** output as input and
run it again.

**Markers:** `EMBED_OK`, `QWEN_OK fp16`, `DATA_OK`, `SMOKE_OK`, `ckpt …`, `FEATURES_DONE`, `JUDGE_DONE`,
`K25_COMPLETE`. Send back the `K25_{part}_outputs` folder (or connect it to the chat).

Built by `notebooks/build_k25_qwen_notebooks.py` (from build_k22_notebooks.py / build_k21_notebooks.py).
"""


def src(c):
    return "".join(c["source"]) if isinstance(c["source"], list) else c["source"]


def build(part):
    tmp = "_k25_tmp.ipynb"
    saved = dict(B21.PARTS)
    B21.PARTS["train_new"] = tmp
    try:
        B21.build_part("train_new")
    finally:
        B21.PARTS.clear(); B21.PARTS.update(saved)
    p_tmp = ROOT / "notebooks" / tmp
    nb = json.loads(p_tmp.read_text()); p_tmp.unlink()
    out_dir = f"/kaggle/working/K25_{part}_outputs"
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
            s = s.replace("if int(i) not in K12][:1090]", "if int(i) not in K12][:2180]"); done["new"] += 1
        if 'DRAW = {"new": sorted(NEW[:545]), "fresh2": sorted(NEW[545:1090])}' in s:
            s = s.replace('DRAW = {"new": sorted(NEW[:545]), "fresh2": sorted(NEW[545:1090])}',
                          'F4 = sorted(NEW[1635:2180])                             # K25: the fourth, never-used block of 545\n'
                          'DRAW = {"new": sorted(NEW[:545]), "fresh2": sorted(NEW[545:1090]), "fresh4a": F4[:273], "fresh4b": F4[273:]}')
            done["draw"] += 1
        if 'assert not (set(DRAW["new"]) & set(DRAW["fresh2"]))' in s:
            s = s.replace('assert not (set(DRAW["new"]) & set(DRAW["fresh2"])) and not ((set(DRAW["new"]) | set(DRAW["fresh2"])) & K12)',
                          'assert not (set(DRAW["new"]) & set(DRAW["fresh2"])) and not ((set(DRAW["new"]) | set(DRAW["fresh2"])) & K12)\n'
                          'assert len(NEW) == 2180 and len(set(NEW)) == 2180 and len(F4) == 545\n'
                          'assert not (set(F4) & (set(NEW[:1635]) | K12)), "fresh4 overlaps an earlier block: STOP"\n'
                          'DS["fresh4a"] = DS["fresh4b"] = TRN')
            done["assert"] += 1
        if "K21_COMPLETE" in s:
            s = s.replace("K21_COMPLETE", "K25_COMPLETE").replace("K21_PARTIAL", "K25_PARTIAL"); done["complete"] += 1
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
