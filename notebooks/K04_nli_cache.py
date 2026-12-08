"""K04 — NLI cache for K01_r2 (Task 9; spec §8/§13).

Paste into Kaggle cells (T4 x2, GPU on, Internet on for the hub download).

Inputs
  - inference_cache_K01_r2.parquet  (add as a Kaggle input: dataset or the K01_r2 notebook output;
    resolved below with a glob so either mount works)
  - code/signals.py, code/nli.py, code/vse.py  -> upload to /kaggle/working/code
    (vse.py must ship too: the anchor checks need the clustering code, spec §13)

Outputs
  - nli_cache_K01.parquet (500 rows; schema per spec §8)
  - nli_cache_K01.config.json (sidecar: nli_hash, config, verbatim templates, resolved revision,
    code/input hashes, library/GPU versions; spec §9)
  - precache_report.json (all-ok report, incl. FORCE_CONTINUE flag)
  - precache_anchors.npz (audit logits for the Wii/elephants/probe checks, spec §15)

Seed: none (no sampling; forward passes are deterministic up to GPU kernel nondeterminism; the
fp16/fp32 check measures that numerical gap).
Then download nli_cache_K01.parquet to data/cache/ and back it up.

--- paste as cells below this line ---
"""
# === Cell 1: imports + config ===
import dataclasses
import glob
import hashlib
import json
import os
import platform
import sys

import numpy as np
import pandas as pd
import torch
import transformers

for p in ("/kaggle/working", "/kaggle/working/code"):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    import nli
    import signals
    import vse
    from signals import NLIConfig, NLI_TEMPLATES
    from nli import (checkpoint_mismatches, fp16_vs_fp32_check, load_nli_model, run_precache_checks,
                     score_item)
except ImportError as e:
    print("/kaggle/working:", os.listdir("/kaggle/working"))
    raise SystemExit(f"upload signals.py + nli.py + vse.py to /kaggle/working/code first ({e})")

FORCE_CONTINUE = False   # spec §13: only for a defect-free implementation failure; recorded in the report
CFG = NLIConfig()
device = "cuda"

# === Cell 2: locate inputs ===
cands = sorted(glob.glob("/kaggle/input/**/inference_cache_K01_r2.parquet", recursive=True))
if not cands:
    raise SystemExit("K01_r2 parquet not found under /kaggle/input - add it as an input (dataset or notebook output)")
if len(cands) > 1:
    print("multiple K01 candidates:", cands)
K01 = cands[0]
OUT = "/kaggle/working/nli_cache_K01.parquet"
SIDECAR = "/kaggle/working/nli_cache_K01.config.json"
CKPT = "/kaggle/working/nli_cache_K01.ckpt.parquet"
print("using K01:", K01)

# === Cell 3: load data + model ===
df = pd.read_parquet(K01)
assert len(df) == 500, f"expected 500 K01_r2 items, got {len(df)}"
model, tok, cidx = load_nli_model(CFG, device)

# === Cell 4: pre-cache checks (ABORT BEFORE THE FULL CACHE, spec §13) ===
report = run_precache_checks(model, tok, cidx, CFG, device)
artifacts = report.pop("artifacts")                                  # audit logits (spec §13/§15)
np.savez("/kaggle/working/precache_anchors.npz", **artifacts)
report["fp16"] = fp16_vs_fp32_check(df.to_dict("records")[:20], CFG, device)
report["fp16_ok"] = report["fp16"]["ok"]
report["force_continue"] = FORCE_CONTINUE
json.dump(report, open("/kaggle/working/precache_report.json", "w"), indent=2)
if not all(report[k] for k in ("wii_ok", "elephants_ok", "probe_ok", "fp16_ok")) and not FORCE_CONTINUE:
    raise SystemExit("pre-cache checks failed; see precache_report.json (fix defects, do not tune config)")

# === Cell 5: full cache with resume (checkpoint every 100) ===
rows = pd.read_parquet(CKPT).to_dict("records") if os.path.exists(CKPT) else []
if rows:
    bad = checkpoint_mismatches(rows, df.to_dict("records"), CFG)
    dupes = len(rows) - len({r.get("item_id") for r in rows})
    if bad or dupes:
        raise SystemExit(f"stale checkpoint: {len(bad)} mismatched row(s), {dupes} duplicate id(s); delete {CKPT}")
done = {r["item_id"] for r in rows}
for item in df.to_dict("records"):
    if item["item_id"] in done:
        continue
    rows.append(score_item(item, model, tok, CFG, device, cidx))
    if len(rows) % 100 == 0:
        pd.DataFrame(rows).to_parquet(CKPT)
        print("checkpointed", len(rows))
if rows:
    pd.DataFrame(rows).to_parquet(OUT)

# === Cell 6: sidecar ===
def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


sidecar = {
    "nli_hash": CFG.nli_hash(),
    "config": dataclasses.asdict(CFG),
    "templates": NLI_TEMPLATES,
    "n_items": len(rows),
    "K01_input": os.path.basename(K01),
    "K01_input_sha256": _sha256_file(K01),
    "model_revision_resolved": rows[0]["model_revision"] if rows else None,
    "revision_resolved": bool(getattr(getattr(model, "config", None), "_commit_hash", None)),
    "file_sha256": {"signals.py": _sha256_file(signals.__file__),
                    "nli.py": _sha256_file(nli.__file__),
                    "vse.py": _sha256_file(vse.__file__)},
    "library_versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "pandas": pd.__version__, "torch": torch.__version__,
                         "transformers": transformers.__version__, "cuda": torch.version.cuda},
    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
}
json.dump(sidecar, open(SIDECAR, "w"), indent=2)
print("done", len(rows))
