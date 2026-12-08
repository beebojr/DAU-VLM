"""Build notebooks/K01r3_K04_kaggle.ipynb: regenerate the image-perturbed answers as in VSE Algorithm 1, then
K04 + Week-1 gate + the pre-declared sensitivity analyses, in one Kaggle run.

Usage (from the project root):  python notebooks/build_k01r3_notebook.py

Why (journal Session 10 cont. 3): K01_r2 drew ONE Gaussian-perturbed image per item and sampled all M = 10
"visual" answers from it (k01-signal-pilot500_r2, cell 5: `batched_sample(perturb(img, ...), q, M, ...)`).
VSE Algorithm 1 (App. A.1) draws the perturbation INSIDE the loop: for m = 1..M: v_m <- T(v; xi_m),
a_m <- VLM(q, v_m; T > 0) - one fresh view per answer. So K01_r2's answers_vis mostly measured sampling noise on
one fixed image, not variation across nearby views. K01_r3 fixes only that: same model (Qwen2.5-VL-7B, 4-bit as
in K01_r2), prompt, M, T, sigma, MAX_NEW_TOKENS and per-item seed (SEED + i); M distinct views from that seed;
a0, answers_txt, refs and the scalar signals are copied from K01_r2 unchanged.

Sources copied verbatim: K01_r2 helper cell (prompt, _trim, batch builder, perturb) and model-load cell (minus
its pip line); the K04 section exactly as build_k04_notebook.py builds it, with the K01 file name r2 -> r3 in
K04 Cell 2 (asserted). The primary config, the anchor rule and the gate are unchanged.
"""
from __future__ import annotations

import base64
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "notebooks"))
import build_k04_notebook as k04  # noqa: E402

R2_NB = ROOT / "notebooks" / "k01-signal-pilot500_r2.ipynb"
OUT = ROOT / "notebooks" / "K01r3_K04_kaggle.ipynb"
EMBED = {**k04.EMBED, "code/sensitivity.py": ROOT / "code/sensitivity.py"}
R2_IN, R3_OUT = "/kaggle/working/k04_inputs/inference_cache_K01_r2.parquet", "/kaggle/working/k04_inputs/inference_cache_K01_r3.parquet"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def r2_cells():
    nb = json.loads(R2_NB.read_text(encoding="utf-8"))
    src = ["".join(c["source"]) for c in nb["cells"]]
    load = src[1]
    helpers = src[3]
    assert "Qwen2_5_VLForConditionalGeneration" in load and load.startswith("!pip install"), "K01_r2 cell 1 changed"
    assert "def perturb(" in helpers and "def build_inputs_batch(" in helpers and "_SHORT" in helpers, "K01_r2 cell 3 changed"
    assert "batched_sample(perturb(img, CFG[\"SIGMA\"], rng), q, CFG[\"M\"]" in src[5], "K01_r2 cell 5 changed"
    load = load.split("\n", 1)[1]           # drop the pip line (installs handled in the environment cell)
    return load, helpers, sha(R2_NB.read_bytes())


def build():
    blobs = {k: p.read_bytes() for k, p in EMBED.items()}
    hashes = {k: sha(b) for k, b in blobs.items()}
    payload = {k: base64.b64encode(b).decode() for k, b in blobs.items()}
    load, helpers, r2_sha = r2_cells()
    md, code = k04.md, k04.code
    nb = [md(f"""
# K01_r3 (visual answers as in VSE Algorithm 1) → K04 → Week-1 gate → sensitivity (Kaggle)

**Why.** K01_r2 sampled all 10 "visual" answers from **one** noisy copy of each image. VSE's Algorithm 1 draws a
**new** noisy view for every answer (`for m = 1..M: v_m ← T(v; ξ_m); a_m ← VLM(q, v_m; T > 0)`). This run regenerates
only those 10 answers per item that way (one answer per view). Everything else is copied from K01_r2 unchanged; the
primary config, the anchor rule and the gate are unchanged. Found **after** the r2 gate result, so the r2 FAIL stays
on record and this is reported as the corrected-implementation rerun on the same 500 items.

**Run settings.** Accelerator **GPU T4 x2**, **Internet on**, and **Add Input → dataset `beebojr/aokvqa-val`**
(the same A-OKVQA val copy K01_r2 used). No token needed. **Save Version → Save & Run All (Commit)**.
Expected ≈ 1.2–1.8 h *(est.; K01_r2 took 2.66 h for four model calls per item, this redoes one)*.

**Markers:** `EMBED_OK`, `QWEN_OK`, `ALIGN_OK`, `ckpt …/500`, `K01R3_OK`, then the K04 markers (`REF_OK`,
`NO_LIBRARY_DEFECT`, `PRECACHE_…`, `done 500`, `GATE: …`), `SENS_OK`, `R3_COMPLETE`.

Sources: K01_r2 notebook sha256 `{r2_sha[:16]}…` (helper + model cells verbatim); K04 cells from `build_k04_notebook.py`.
Built by `notebooks/build_k01r3_notebook.py`.
"""),
          code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
import importlib.util, subprocess, sys, time
import torch, transformers
T0 = time.time()
need = [p for m, p in (("bitsandbytes", "bitsandbytes"), ("qwen_vl_utils", "qwen-vl-utils"), ("accelerate", "accelerate"),
                       ("datasets", "datasets"), ("sentencepiece", "sentencepiece")) if importlib.util.find_spec(m) is None]
try:
    import google.protobuf  # noqa: F401  (DeBERTa-v2 tokenizer)
except ModuleNotFoundError:
    need.append("protobuf")
if need:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=True)
print("installed:", need or "nothing")
print("python", sys.version.split()[0], "| torch", torch.__version__, "| transformers", transformers.__version__,
      "| GPUs", torch.cuda.device_count())
assert torch.cuda.is_available(), "turn on the GPU accelerator (GPU T4 x2)"
"""),
          md("## 0. Embedded code + K01_r2 (sha256-verified)"),
          code(f"""
import base64, hashlib, pathlib
PAYLOAD = {json.dumps(payload)}
HASHES = {json.dumps(hashes, indent=1)}
for rel, b64 in PAYLOAD.items():
    data = base64.b64decode(b64)
    assert hashlib.sha256(data).hexdigest() == HASHES[rel], f"corrupt embed: {{rel}}"
    p = pathlib.Path("/kaggle/working") / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    print(f"{{HASHES[rel][:12]}}  {{len(data):>8}} B  {{p}}")
print("EMBED_OK")
"""),
          md("## 1. Qwen2.5-VL-7B (K01_r2 model cell, verbatim) + A-OKVQA val"),
          code(load + """
import glob
from datasets import load_from_disk
cands = sorted(glob.glob("/kaggle/input/**/aokvqa_val", recursive=True))
assert cands, "add the dataset beebojr/aokvqa-val as an input (Add Input -> Datasets)"
ds = load_from_disk(cands[0]); print("dataset:", cands[0], len(ds))
print("QWEN_OK")
"""),
          md("## 2. K01_r2 helpers (verbatim): prompt, trimming, batching, `perturb`"),
          code(helpers),
          md("""
## 3. Alignment check, then the visual answers as in Algorithm 1
Every item must match K01_r2 (same question, same refs) before anything is regenerated. Per item: the K01_r2 seed
(`SEED + i`), **M = 10 independent views** drawn from it, **one sampled answer per view** (T = 1.0, 8 new tokens),
all 10 views in one batch (same cost as K01_r2's batch of 10 copies).
"""),
          code(f"""
import numpy as np, pandas as pd
CFG = dict(M=10, TEMP=1.0, SIGMA=20, MAX_NEW_TOKENS=8, SEED=0, N_ITEMS=500, CKPT_EVERY=100)   # = K01_r2
R2 = pd.read_parquet("{R2_IN}")
assert len(R2) == CFG["N_ITEMS"] and list(R2["item_id"]) == list(range(CFG["N_ITEMS"]))
for i in range(CFG["N_ITEMS"]):
    ex = ds[i]
    assert ex["question"] == R2.at[i, "question"], f"item {{i}}: question differs from K01_r2"
    assert [str(x) for x in parse_refs(ex["direct_answers"])] == [str(x) for x in R2.at[i, "refs"]], f"item {{i}}: refs differ"
    assert int(R2.at[i, "seed_perturb"]) == CFG["SEED"] + i
print("ALIGN_OK", len(R2), "items match K01_r2")

@torch.no_grad()
def batched_sample_views(images, question, temperature, max_new_tokens):
    # one sampled answer per (distinct) perturbed view - VSE Algorithm 1, a_m <- VLM(q, v_m; T > 0)
    inp = build_inputs_batch(list(images), [question] * len(images))
    out = model.generate(**inp, do_sample=True, temperature=temperature, max_new_tokens=max_new_tokens)
    gen = out[:, inp["input_ids"].shape[1]:]
    return [_trim(s) for s in processor.batch_decode(gen, skip_special_tokens=True)]
"""),
          code(f"""
import os, time
torch.manual_seed(CFG["SEED"])
CKPT = "/kaggle/working/k01r3_ckpt.parquet"
done = pd.read_parquet(CKPT).set_index("item_id")["answers_vis"].to_dict() if os.path.exists(CKPT) else {{}}
vis_new, t0 = dict(done), time.perf_counter()
for i in range(CFG["N_ITEMS"]):
    if i in vis_new:
        continue
    ex = ds[i]
    rng = np.random.default_rng(CFG["SEED"] + i)                  # K01_r2's per-item perturbation seed
    views = [perturb(ex["image"], CFG["SIGMA"], rng) for _ in range(CFG["M"])]   # M independent views
    vis_new[i] = batched_sample_views(views, ex["question"], CFG["TEMP"], CFG["MAX_NEW_TOKENS"])
    if (i + 1) % CFG["CKPT_EVERY"] == 0:
        pd.DataFrame({{"item_id": list(vis_new), "answers_vis": list(vis_new.values())}}).to_parquet(CKPT)
        print(f"ckpt {{i + 1}}/{{CFG['N_ITEMS']}}  elapsed {{(time.perf_counter() - t0) / 60:.1f}} min", flush=True)
R3 = R2.copy()
R3["answers_vis"] = [np.array(vis_new[i], dtype=object) for i in range(CFG["N_ITEMS"])]
R3["split_id"] = "vse_pilot_v1_r3"
R3.to_parquet("{R3_OUT}")
"""),
          code(f"""
import sys; sys.path.insert(0, "/kaggle/working/code")
from signals import normalize_answer
def _stats(col):
    u = [len({{normalize_answer(a) for a in xs if normalize_answer(a)}}) for xs in col]
    single = np.mean([x == 1 for x in u])
    return float(np.median(u)), float(np.mean(u)), float(single)
for name, df_ in (("K01_r2", R2), ("K01_r3", R3)):
    med, mean, single = _stats(df_["answers_vis"]); print(f"{{name}} answers_vis: unique strings median {{med}}, mean {{mean:.2f}}, single-string items {{single:.3f}}")
med, mean, single = _stats(R2["answers_txt"]); print(f"answers_txt (unchanged): unique median {{med}}, mean {{mean:.2f}}, single-string {{single:.3f}}")
empties = sum(not str(a).strip() for xs in R3["answers_vis"] for a in xs); print("empty visual answers:", empties)
assert R3.shape == R2.shape and (R3.drop(columns=["answers_vis", "split_id"]).equals(R2.drop(columns=["answers_vis", "split_id"])))
for i in (0, 1):
    print("\\nQ:", R3.at[i, "question"], "| a0:", R3.at[i, "a0"]); print("  r2 vis:", list(R2.at[i, "answers_vis"])); print("  r3 vis:", list(R3.at[i, "answers_vis"]))
print("K01R3_OK", R3.shape)
del model; import gc; gc.collect(); torch.cuda.empty_cache()   # free the GPU for DeBERTa
"""),
          md("# K04 on K01_r3 (cells as in `K04_nli_cache_kaggle.ipynb`; K01 file name r2 → r3)")]

    titles = {1: "imports + config", 2: "locate inputs", 3: "load data + model",
              4: "pre-cache checks (abort before the full cache, spec §13)",
              5: "full cache with resume (checkpoint every 100)", 6: "sidecar"}
    for i, (head, body) in enumerate(k04.k04_cells(), start=1):
        if i == 2:
            assert body.count("inference_cache_K01_r2.parquet") == 2
            body = body.replace("inference_cache_K01_r2.parquet", "inference_cache_K01_r3.parquet")
        nb.append(md(f"## K04 Cell {i}: {titles[i]}"))
        nb.append(code(head + "\n" + body))
        if i == 3:
            nb.append(md(k04.DIAG_MD))
            nb.append(code(k04.DIAG_CODE))
        if i == 4:
            nb.append(code(k04.GUARD))
    nb.append(md("## Week-1 gate on K01_r3 (`code/run_gate.py`, primary config unchanged)"))
    nb.append(code("""
import sys; sys.path.insert(0, "/kaggle/working/code")
import run_gate
try:
    GATE = run_gate.main(["--k01", K01, "--nli", OUT, "--out-dir", "/kaggle/working/gate"])
    GATE_STATUS = GATE["gate_verdict"]
except SystemExit as e:
    GATE_STATUS = str(e); print("GATE_NOT_A_RESULT:", GATE_STATUS)
"""))
    nb.append(md("## Pre-declared sensitivity / exploratory analyses (`code/sensitivity.py`; never change the verdict)"))
    nb.append(code("""
import sensitivity
try:
    SENS = sensitivity.main(["--k01", K01, "--nli", OUT, "--out-dir", "/kaggle/working/gate"]); print("SENS_OK")
except Exception as e:
    print("SENS_FAILED (gate result unaffected):", repr(e))
"""))
    nb.append(md("## Bundle"))
    nb.append(code(f"""
import shutil, glob, os
B = "/kaggle/working/K01r3_outputs"; os.makedirs(B, exist_ok=True)
for f in ["{R3_OUT}", OUT, SIDECAR, "/kaggle/working/precache_report.json", "/kaggle/working/precache_anchors.npz",
          "/kaggle/working/anchor_diagnostic.json", "/kaggle/working/anchor_ref_tf4.json", *glob.glob("/kaggle/working/gate/*")]:
    if not os.path.exists(f):
        print("missing (not bundled):", f); continue
    shutil.copy(f, B)
!sha256sum /kaggle/working/K01r3_outputs/*
shutil.make_archive("/kaggle/working/K01r3_outputs", "zip", B)
print(f"total runtime {{(time.time() - T0) / 60:.1f}} min (measured)")
print("R3_COMPLETE | gate:", GATE_STATUS)
"""))
    doc = {"cells": nb, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                     "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    OUT.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print("wrote", OUT, sha(OUT.read_bytes()))
    for k, h in hashes.items():
        print(f"  {h}  {k}")


if __name__ == "__main__":
    build()
