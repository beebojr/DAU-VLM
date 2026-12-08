"""Build notebooks/K18_vizwiz_fresh_kaggle.ipynb: K18's fresh test set (docs/K18_FRESH_CONFIRM_PREDECLARATION.md).

  python notebooks/build_k18_vizwiz_fresh_notebook.py [LAVE_DIR]

K16's notebook with one change only: the sample. 545 VizWiz-VQA val questions in neither K16 nor K17, drawn with
default_rng(20261109) from the 3,229 that remain. The K16 and K17 draws are recomputed and checked against their
printed hashes. Everything else is K16's, built by K16's builder (as K17).
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "notebooks"))
import build_k07_k08_notebooks as B  # noqa: E402
import build_k16_vizwiz_notebook as K16  # noqa: E402
import build_k17_vizwiz_recal_notebook as K17  # noqa: E402

SEED_FRESH, N = 20261109, 545
K17_HASH = "2033d2a5c386a77f"

NEW_SAMPLE = (f"_K16 = sorted(int(x) for x in np.random.default_rng({K16.SEED}).choice(len(_vw), {K16.N}, replace=False))\n"
              "import hashlib as _h\n"
              f'assert _h.sha256(str(_K16).encode()).hexdigest()[:16] == "{K17.K16_HASH}", "K16 draw differs: STOP and report"\n'
              "_R1 = sorted(set(range(len(_vw))) - set(_K16))\n"
              f"_K17 = sorted(_R1[int(i)] for i in np.random.default_rng({K17.SEED_CAL}).choice(len(_R1), {K17.N}, replace=False))\n"
              f'assert _h.sha256(str(_K17).encode()).hexdigest()[:16] == "{K17_HASH}", "K17 draw differs: STOP and report"\n'
              "_REST = sorted(set(range(len(_vw))) - set(_K16) - set(_K17))\n"
              f"assert len(_REST) == 4319 - {K16.N} - {K17.N}\n"
              f"FRESH = sorted(_REST[int(i)] for i in np.random.default_rng({SEED_FRESH}).choice(len(_REST), {N}, replace=False))\n"
              "assert not set(FRESH) & (set(_K16) | set(_K17)), \"K18 overlaps K16 or K17: STOP\"\n"
              'print("K18 fresh sample disjoint from K16 and K17:", len(FRESH), "of", len(_REST))\n')

TITLE = """
# K18 — a fresh, untouched test of the real-photo rules (VizWiz-VQA)

**Why.** G2 re-certified the answer cutoff on real photos, but its test set had been seen before. K18 runs K16's
exact pipeline on **545 VizWiz questions that no earlier step used** (none in K16 or K17). `code/k18_eval.py` fits
the rules on K16 + K17 and tests them once on these questions. Rules were written before this notebook
(`docs/K18_FRESH_CONFIRM_PREDECLARATION.md`). Nothing is fitted inside the notebook.

**Run settings.** Accelerator **GPU T4 x2**, **Internet on** (downloads the VizWiz-VQA validation split, about
2.1 GB). No input dataset. **Save Version → Save & Run All (Commit)**. Expected ≈ 3–5 h *(est.; K16 and K17 took about
the same)*. If it stops, attach this notebook's output as input and run again: it continues where it stopped.

**Markers:** `EMBED_OK`, `K16 VizWiz` (the pipeline is K16's), `K18 fresh sample disjoint from K16 and K17: 545`,
`FRESH_ITEMS 545`, `QWEN_OK fp16`, `SMOKE_OK`, `ckpt …/545`, `GEN_DONE`, `NUMERIC_CHECK`, `EXTRAS_DONE`,
`ANSWERABILITY_DONE`, `JUDGE_DONE`, `RETRY_JUDGE_DONE`, `NLI_DONE`, `QUALITY_DONE`, `K18_VIZWIZ_COMPLETE`. The VSE
verdict printed near the end is not used. Send back `K18_vizwiz_outputs.zip`.

Built by `notebooks/build_k18_vizwiz_fresh_notebook.py` from K16's builder.
"""


def build(lave_dir):
    K16.OUT_NAME, K16.ANS, K16.MARKER = "K18_vizwiz_outputs", "k18_vizwiz_answers.jsonl", "K18_VIZWIZ_COMPLETE"
    assert K16.DS_NEW.count(K17.OLD_SAMPLE) == 1, "K16 sample line not found: STOP"
    K16.DS_NEW = K16.DS_NEW.replace(K17.OLD_SAMPLE, NEW_SAMPLE).replace(
        'import hashlib as _h\nprint("FRESH_ITEMS"', 'print("FRESH_ITEMS"')
    cells, hashes = K16.build(lave_dir)
    idx = [k for k, c in enumerate(cells) if c["cell_type"] == "markdown" and "# K16 — the decision rule" in B.src(c)]
    assert len(idx) == 1, idx
    cells[idx[0]] = B.md(TITLE)
    joined = "\n".join(B.src(c) for c in cells if c["cell_type"] == "code")
    assert joined.count("default_rng(20261109)") == 1 and K17_HASH in joined and K17.K16_HASH in joined
    assert "K18_vizwiz_outputs" in joined and "K16_vizwiz_outputs" not in joined and "K17_vizwiz" not in joined
    assert "k18_vizwiz_answers.jsonl" in joined and "K18_VIZWIZ_COMPLETE" in joined
    return cells, hashes


if __name__ == "__main__":
    lave = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else B.K6.LAVE_DEFAULT
    cells, hashes = build(lave)
    B.write(cells, ROOT / "notebooks" / "K18_vizwiz_fresh_kaggle.ipynb")
    for k, h in sorted(hashes.items()):
        print(f"  {h[:16]}  {k}")
