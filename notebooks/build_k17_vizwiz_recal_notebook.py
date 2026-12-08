"""Build notebooks/K17_vizwiz_recal_kaggle.ipynb: G2's calibration run (docs/G2_VIZWIZ_RECAL_PREDECLARATION.md).

  python notebooks/build_k17_vizwiz_recal_notebook.py [LAVE_DIR]

K16's notebook with one change only: the sample. 545 VizWiz-VQA val questions NOT in K16's sample, drawn with
default_rng(20261108) from the 3,774 that remain. K16's draw is recomputed in the notebook and checked against its
printed hash (9c579c08998b977a). Everything else (model, photo shrinking, signals, answerability, quality features,
labels, judge, output file names of the extra CSVs) is K16's, built by K16's builder.
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "notebooks"))
import build_k07_k08_notebooks as B  # noqa: E402
import build_k16_vizwiz_notebook as K16  # noqa: E402

SEED_CAL, N = 20261108, 545
K16_HASH = "9c579c08998b977a"

OLD_SAMPLE = (f"FRESH = sorted(int(x) for x in np.random.default_rng({K16.SEED}).choice(len(_vw), {K16.N}, replace=False))\n")
NEW_SAMPLE = (f"_K16 = sorted(int(x) for x in np.random.default_rng({K16.SEED}).choice(len(_vw), {K16.N}, replace=False))\n"
              "import hashlib as _h\n"
              f'assert _h.sha256(str(_K16).encode()).hexdigest()[:16] == "{K16_HASH}", "K16 draw differs: STOP and report"\n'
              "_REST = sorted(set(range(len(_vw))) - set(_K16))\n"
              f"assert len(_REST) == 4319 - {K16.N}\n"
              f"FRESH = sorted(_REST[int(i)] for i in np.random.default_rng({SEED_CAL}).choice(len(_REST), {N}, replace=False))\n"
              "assert not set(FRESH) & set(_K16), \"calibration overlaps K16: STOP\"\n"
              'print("K17 calibration sample disjoint from K16:", len(FRESH), "of", len(_REST))\n')

TITLE = f"""
# K17 — G2: re-certify the answer cutoff on real photos (VizWiz-VQA calibration run)

**Why.** K16 showed that the cutoff set on A-OKVQA gives a wrong share of 0.355 on real VizWiz photos instead of
0.20. K17 runs K16's exact pipeline on **545 different VizWiz questions** (none in K16's sample). `code/g2_eval.py`
then re-certifies the cutoff on these questions and tests it once on K16's saved outputs. Rules were written before
this notebook (`docs/G2_VIZWIZ_RECAL_PREDECLARATION.md`). Nothing is fitted inside the notebook.

**Run settings.** Accelerator **GPU T4 x2**, **Internet on** (downloads the VizWiz-VQA validation split, about
2.1 GB). No input dataset. **Save Version → Save & Run All (Commit)**. Expected ≈ 3–5 h *(est.; K16 took about the
same)*. If it stops, attach this notebook's output as input and run again: it continues where it stopped.

**Markers:** `EMBED_OK`, `K16 VizWiz` (the pipeline is K16's), `K17 calibration sample disjoint from K16: 545`,
`FRESH_ITEMS 545`, `QWEN_OK fp16`, `SMOKE_OK`, `ckpt …/545`, `GEN_DONE`, `NUMERIC_CHECK`, `EXTRAS_DONE`,
`ANSWERABILITY_DONE`, `JUDGE_DONE`, `RETRY_JUDGE_DONE`, `NLI_DONE`, `QUALITY_DONE`, `K17_VIZWIZ_COMPLETE`. The VSE
verdict printed near the end is not used. Send back `K17_vizwiz_outputs.zip`.

Built by `notebooks/build_k17_vizwiz_recal_notebook.py` from K16's builder.
"""


def build(lave_dir):
    K16.OUT_NAME, K16.ANS, K16.MARKER = "K17_vizwiz_outputs", "k17_vizwiz_answers.jsonl", "K17_VIZWIZ_COMPLETE"
    assert K16.DS_NEW.count(OLD_SAMPLE) == 1, "K16 sample line not found: STOP"
    K16.DS_NEW = K16.DS_NEW.replace(OLD_SAMPLE, NEW_SAMPLE).replace(
        'import hashlib as _h\nprint("FRESH_ITEMS"', 'print("FRESH_ITEMS"')
    cells, hashes = K16.build(lave_dir)
    idx = [k for k, c in enumerate(cells) if c["cell_type"] == "markdown" and "# K16 — the decision rule" in B.src(c)]
    assert len(idx) == 1, idx
    cells[idx[0]] = B.md(TITLE)
    joined = "\n".join(B.src(c) for c in cells if c["cell_type"] == "code")
    assert joined.count("default_rng(20261108)") == 1 and joined.count(K16_HASH) == 1
    assert "K17_vizwiz_outputs" in joined and "K16_vizwiz_outputs" not in joined
    assert "k17_vizwiz_answers.jsonl" in joined and "k16_vizwiz_answers" not in joined
    assert "K17_VIZWIZ_COMPLETE" in joined
    return cells, hashes


if __name__ == "__main__":
    lave = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else B.K6.LAVE_DEFAULT
    cells, hashes = build(lave)
    B.write(cells, ROOT / "notebooks" / "K17_vizwiz_recal_kaggle.ipynb")
    for k, h in sorted(hashes.items()):
        print(f"  {h[:16]}  {k}")
