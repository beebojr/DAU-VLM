"""Build notebooks/K05_sigma_diagnostic_kaggle.ipynb: does Gaussian pixel noise change Qwen2.5-VL's answers?

Usage (from the project root):  python notebooks/build_k05_sigma_notebook.py

Descriptive diagnostic on dev items 500-599 only (pre-declared in docs/K05_sigma_diagnostic_PREDECLARATION.md).
No NLI, no AUROC, no gate. Items 0-499 (Week-1 pilot) and 600-1144 (holdout) are not touched.
Sources copied verbatim: the K01_r2 model cell (minus its pip line) and helper cell (prompt, _trim, batching,
perturb), exactly as build_k01r3_notebook.py does, so the model, prompt and noise function are identical to K01.
"""
from __future__ import annotations

import base64
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "notebooks"))
import build_k01r3_notebook as r3  # noqa: E402

OUT = ROOT / "notebooks" / "K05_sigma_diagnostic_kaggle.ipynb"
EMBED = {"code/signals.py": ROOT / "code/signals.py", "code/vse.py": ROOT / "code/vse.py",   # signals imports vse
         "code/sigma_diag.py": ROOT / "code/sigma_diag.py"}


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(keepends=True)}


def build():
    blobs = {k: p.read_bytes() for k, p in EMBED.items()}
    hashes = {k: hashlib.sha256(b).hexdigest() for k, b in blobs.items()}
    payload = {k: base64.b64encode(b).decode() for k, b in blobs.items()}
    load, helpers, r2_sha = r3.r2_cells()
    nb = [md(f"""
# K05 — σ diagnostic: does pixel noise change Qwen2.5-VL's answers? (descriptive, dev items only)

**Why.** K01_r3 followed VSE Algorithm 1 (a fresh σ = 20 noisy view per answer) and the Week-1 gate still failed;
the "visual" answers were as diverse as plain text-only sampling (5.04 vs 5.00 distinct answers per item). Hypothesis:
σ = 20 barely changes what Qwen answers, so the visual signal is mostly sampling noise. This notebook measures that
**directly** — no NLI, no AUROC, no gate — on **dev items 500–599** (not the 500 pilot items, and not the holdout
600–1144, which stays untouched for any future confirmatory test).

**Per item:** greedy answer on the clean image (a0) · 10 greedy answers on 10 clean copies (numerics control) ·
10 sampled answers on the clean image (T = 1.0) · for σ ∈ {{10, 20, 40, 80}}: 10 independent noisy views, one greedy +
one sampled answer each · one greedy answer on a uniform grey image (no visual information).

**Run settings.** Accelerator **GPU T4 x2** (one GPU is used), **Internet on**, **Add Input → dataset
`beebojr/aokvqa-val`**. No token. **Save Version → Save & Run All (Commit)**. Expected ≈ 1.7–2.3 h *(est.: ~10,100
generations; K01_r3 measured 0.67 s per answer in batches of 10)*. Checkpoint every 10 items.

**Pre-declared** in `docs/K05_sigma_diagnostic_PREDECLARATION.md` (grid, items, reading rules). **Markers:**
`EMBED_OK`, `QWEN_OK`, `SPLIT_OK`, `ckpt …/100`, `ANSWERS_OK`, `K05_REPORT_OK`, `K05_COMPLETE`.

Sources: K01_r2 notebook sha256 `{r2_sha[:16]}…` (model + helper cells verbatim). Built by
`notebooks/build_k05_sigma_notebook.py`.
"""),
          code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
import importlib.util, subprocess, sys, time
import torch, transformers
T0 = time.time()
need = [p for m, p in (("bitsandbytes", "bitsandbytes"), ("qwen_vl_utils", "qwen-vl-utils"), ("accelerate", "accelerate"),
                       ("datasets", "datasets")) if importlib.util.find_spec(m) is None]
if need:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=True)
print("installed:", need or "nothing")
print("python", sys.version.split()[0], "| torch", torch.__version__, "| transformers", transformers.__version__,
      "| GPUs", torch.cuda.device_count())
assert torch.cuda.is_available(), "turn on the GPU accelerator (GPU T4 x2)"
"""),
          md("## 0. Embedded code (sha256-verified)"),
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
sys.path.insert(0, "/kaggle/working/code")
import sigma_diag as SD
print("EMBED_OK | grid", SD.SIGMAS, "| M", SD.M, "| T", SD.TEMP, "| max tokens", SD.MAX_NEW_TOKENS, "| dev", SD.DEV)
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
## 3. The dev / holdout split (written down before any answer is generated)
Items 0–499 = the Week-1 pilot (K01–K04), 500–599 = this diagnostic, 600–1144 = holdout, untouched.
"""),
          code("""
import numpy as np, json, os
assert len(ds) == 1145, len(ds)
def _qid(ex):
    return ex.get("question_id") if hasattr(ex, "get") else None
split = {"pilot": [0, 499], "dev_k05": [500, 599], "holdout": [600, 1144],
         "dev_question_ids": [_qid(ds[i]) for i in SD.DEV],
         "dev_questions_sha256": hashlib.sha256("\\n".join(ds[i]["question"] for i in SD.DEV).encode()).hexdigest(),
         "holdout_questions_sha256": hashlib.sha256("\\n".join(ds[i]["question"] for i in SD.HOLDOUT).encode()).hexdigest()}
os.makedirs("/kaggle/working/K05_outputs", exist_ok=True)
json.dump(split, open("/kaggle/working/K05_outputs/vse_split.json", "w"), indent=1)
print("SPLIT_OK", {k: v for k, v in split.items() if k != "dev_question_ids"})
"""),
          md("""
## 4. Generate (checkpoint every 10 items)
Greedy and sampled answers both use the K01 prompt and 8 new tokens. Noise: K01's `perturb` (per-pixel Gaussian, σ on the
0–255 scale, clipped). Each σ uses its own seeded generator per item, so a resumed run gives the same views.
"""),
          code("""
from PIL import Image

@torch.no_grad()
def batched_greedy(images, question, max_new_tokens):
    inp = build_inputs_batch(list(images), [question] * len(images))
    out = model.generate(**inp, do_sample=False, max_new_tokens=max_new_tokens)
    gen = out[:, inp["input_ids"].shape[1]:]
    return [_trim(s) for s in processor.batch_decode(gen, skip_special_tokens=True)]

@torch.no_grad()
def batched_sampled(images, question, temperature, max_new_tokens):
    inp = build_inputs_batch(list(images), [question] * len(images))
    out = model.generate(**inp, do_sample=True, temperature=temperature, max_new_tokens=max_new_tokens)
    gen = out[:, inp["input_ids"].shape[1]:]
    return [_trim(s) for s in processor.batch_decode(gen, skip_special_tokens=True)]

CKPT = "/kaggle/working/K05_outputs/k05_answers.jsonl"
done = {json.loads(l)["item"] for l in open(CKPT)} if os.path.exists(CKPT) else set()
t0 = time.perf_counter()
for n, i in enumerate(SD.DEV, start=1):
    if i in done:
        continue
    ex = ds[i]; img, q = ex["image"], ex["question"]                 # as K01 (no conversion)
    torch.manual_seed(SD.SEED + i)                                   # sampling stream per item (resume-safe)
    clean_greedy = batched_greedy([img] * SD.M, q, SD.MAX_NEW_TOKENS)
    rec = {"item": i, "question": q, "refs": [str(x) for x in parse_refs(ex["direct_answers"])],
           "a0": clean_greedy[0], "clean_greedy": clean_greedy,
           "clean_sampled": batched_sampled([img] * SD.M, q, SD.TEMP, SD.MAX_NEW_TOKENS), "greedy": {}, "sampled": {}}
    for s in SD.SIGMAS:
        rng = np.random.default_rng([SD.SEED, i, s])
        views = [perturb(img, s, rng) for _ in range(SD.M)]           # M independent views (VSE Algorithm 1)
        rec["greedy"][str(s)] = batched_greedy(views, q, SD.MAX_NEW_TOKENS)
        rec["sampled"][str(s)] = batched_sampled(views, q, SD.TEMP, SD.MAX_NEW_TOKENS)
    rec["grey"] = batched_greedy([Image.new("RGB", img.size, (128, 128, 128))], q, SD.MAX_NEW_TOKENS)[0]
    with open(CKPT, "a") as fh:
        fh.write(json.dumps(rec) + "\\n")
    if n % 10 == 0:
        print(f"ckpt {n}/{len(SD.DEV)}  elapsed {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
recs = [json.loads(l) for l in open(CKPT)]
assert sorted(r["item"] for r in recs) == list(SD.DEV)
r0 = recs[0]
print("example:", r0["question"], "| a0:", r0["a0"], "| σ=20 greedy:", r0["greedy"]["20"][:5], "| σ=80 greedy:", r0["greedy"]["80"][:5],
      "| grey:", r0["grey"])
print("ANSWERS_OK", len(recs))
"""),
          md("## 5. Report (pre-declared reading rules; `code/sigma_diag.py`)"),
          code("""
S, V = SD.main(["--answers", CKPT, "--out-dir", "/kaggle/working/K05_outputs"])
print("K05_REPORT_OK")
"""),
          md("## 6. Bundle"),
          code("""
import shutil
!sha256sum /kaggle/working/K05_outputs/*
shutil.make_archive("/kaggle/working/K05_outputs", "zip", "/kaggle/working/K05_outputs")
print(f"total runtime {(time.time() - T0) / 60:.1f} min (measured)")
print("K05_COMPLETE")
""")]
    doc = {"cells": nb, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                     "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    OUT.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print("wrote", OUT, hashlib.sha256(OUT.read_bytes()).hexdigest())
    for k, h in hashes.items():
        print(f"  {h}  {k}")


if __name__ == "__main__":
    build()
