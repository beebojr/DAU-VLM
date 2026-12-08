"""Build the two K25 checker notebooks (docs/K25_DAUVLM_V4_PREDECLARATION.md §2): K24's checker notebook code,
unchanged, run on the candidates of the K25 Qwen notebooks (CONFIRM-4 = fresh4a, fresh4b).

Only the embedded candidates (read from the K25 Qwen outputs), the part names, the output folder, the header and the
dataset map entry for the new split names differ from K24.

  python notebooks/build_k25_checker_notebooks.py [--root results/innovation/K25_outputs] [--parts fresh4a,fresh4b]

(--root/--parts other than the defaults are for the plumbing test on already-seen K22 outputs only.)
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))
import build_k23_recheck_notebooks as B23  # noqa: E402
import build_k24_checker_notebooks as B24  # noqa: E402

DEFAULT_ROOT = ROOT / "results/innovation/K25_outputs"
DS_OLD = 'DS = {"partA": VAL, "partB": VAL, "fresh": TRN, "new": TRN, "fresh2": TRN}'


def header(part, n_jobs, n_cands):
    return f"""
# K25 checker ({part}) — DAU-VLM v4 confirmation, checker part

**Why.** DAU-VLM v4 = v3 + a second model (Idefics3-8B-Llama3) checking Qwen's answers. Rules:
`docs/K25_DAUVLM_V4_PREDECLARATION.md`, written before any K25 data. This notebook runs **K24's checker code
unchanged** on the answers Qwen gave in `K25_{part}` (never-used questions). **Nothing is fitted here; Qwen is not
loaded.**

**This notebook:** {n_jobs} question-versions and {n_cands} of Qwen's answers.

**Run settings.** Accelerator **GPU T4 x2**, **Internet on**. No input dataset needed.
**Save Version → Save & Run All (Commit)**. Expected about 2 h *(est.)*. If it says PARTIAL, attach **this
notebook's own** output as input and run again.

**Markers:** `EMBED_OK`, `CHECKER_OK fp16`, `DATA_OK`, `SMOKE_OK`, `ckpt …`, `CHECK_DONE`, `JUDGE_DONE`,
`K24_CHECKER_COMPLETE`. Send back the `K25_checker_{part}_outputs` folder (or connect it to the chat).

Built by `notebooks/build_k25_checker_notebooks.py` from `notebooks/build_k24_checker_notebooks.py`.
"""


def build(part, root=DEFAULT_ROOT):
    root = Path(root)
    jobs = [json.loads(l) for l in open(root / part / "jobs.jsonl") if l.strip()]
    cands = [json.loads(l) for l in open(root / part / "cands.jsonl") if l.strip()]
    n_jobs = len({j["key"] for j in jobs if any(c["key"] == j["key"] for c in cands[:0])} or {c["key"] for c in cands})
    n_c = len(cands)
    saved = (B23.K21_OUT, dict(B23.EXPECTED), dict(B24.PARTS), B24.header, B24.data_cell)
    data0 = B24.data_cell()
    assert data0.count(DS_OLD) == 1
    try:
        B23.K21_OUT = root
        B23.EXPECTED[part] = (n_jobs, n_c)
        B24.PARTS.clear(); B24.PARTS[part] = f"K25_checker_{part}_kaggle.ipynb"
        B24.header = lambda p: header(p, n_jobs, n_c)
        B24.data_cell = lambda: data0.replace(DS_OLD, DS_OLD[:-1] + f', "{part}": TRN}}')
        out = B24.build_part(part)
    finally:
        B23.K21_OUT, (B23.EXPECTED.clear() or B23.EXPECTED.update(saved[1])), (B24.PARTS.clear() or B24.PARTS.update(saved[2]))
        B24.header, B24.data_cell = saved[3], saved[4]
    text = out.read_text()
    text = text.replace(f"/kaggle/working/K24_checker_{part}_outputs", f"/kaggle/working/K25_checker_{part}_outputs")
    assert f"K25_checker_{part}_outputs" in text and f"K24_checker_{part}_outputs" not in text
    out.write_text(text)
    print("  ->", out.name, "sha256", hashlib.sha256(out.read_bytes()).hexdigest()[:16])
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    root = Path(a[a.index("--root") + 1]) if "--root" in a else DEFAULT_ROOT
    parts = a[a.index("--parts") + 1].split(",") if "--parts" in a else ["fresh4a", "fresh4b"]
    for p in parts:
        build(p, root)
