"""Build notebooks/K04_nli_cache_kaggle.ipynb: a self-contained Kaggle notebook for K04 + the Week-1 gate.

Usage (from the project root):  python notebooks/build_k04_notebook.py

Why a builder: notebooks/K04_nli_cache.py stays the reviewed source of truth (Claude K04 v2 review =
GO-with-nits). Its six cells are copied VERBATIM, except two asserted, additive substitutions:
Cell 2's input glob also looks in /kaggle/working/k04_inputs (where this notebook writes the embedded
K01_r2), and Cell 4 prints the pre-cache report before its abort test (so a failure shows its reason
in the log; the checks and the abort are unchanged).

What the notebook adds around those cells:
  - an embed cell: writes signals.py, nli.py, vse.py, run_gate.py and inference_cache_K01_r2.parquet
    (base64, sha256-verified) so nothing has to be uploaded as a Kaggle dataset by hand;
  - an environment cell: installs sentencepiece/protobuf only if missing, and checks that the Hugging
    Face hub is reachable (fails in seconds if Internet is off, instead of after model loading);
  - after Cell 3, the anchor diagnostic (code/anchor_diag.py + code/anchor_ref_tf4.py): tests for an implementation
    defect against an independent transformers 4.46.3 run; sets FORCE_CONTINUE only if none is found and the student's
    ALLOW_ANCHOR_DEVIATION flag is True (spec §13 defect-free path; rule fixed 2026-10-26 before any gate result);
  - after Cell 4, a guard: probe/fp16 failures are never forced; marker PRECACHE_OK or PRECACHE_FORCED;
  - the Week-1 gate (code/run_gate.py, CPU) on the fresh cache; a STOP/INVALID verdict is caught so the
    outputs are still zipped; the total runtime is printed (measured).
"""
from __future__ import annotations

import base64
import hashlib
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "notebooks" / "K04_nli_cache.py"
OUT = ROOT / "notebooks" / "K04_nli_cache_kaggle.ipynb"
EMBED = {"code/signals.py": ROOT / "code/signals.py", "code/nli.py": ROOT / "code/nli.py",
         "code/vse.py": ROOT / "code/vse.py", "code/run_gate.py": ROOT / "code/run_gate.py",
         "code/anchor_diag.py": ROOT / "code/anchor_diag.py", "code/anchor_ref_tf4.py": ROOT / "code/anchor_ref_tf4.py",
         "k04_inputs/inference_cache_K01_r2.parquet": ROOT / "data/cache/inference_cache_K01_r2.parquet"}

CELL2_OLD = 'cands = sorted(glob.glob("/kaggle/input/**/inference_cache_K01_r2.parquet", recursive=True))'
CELL4_OLD = 'json.dump(report, open("/kaggle/working/precache_report.json", "w"), indent=2)\n'
CELL4_NEW = CELL4_OLD + 'print(json.dumps(report, indent=2))   # notebook: show WHY a check failed, before the abort below\n'
CELL2_NEW = ('cands = sorted(glob.glob("/kaggle/input/**/inference_cache_K01_r2.parquet", recursive=True)\n'
             '               + glob.glob("/kaggle/working/k04_inputs/inference_cache_K01_r2.parquet"))'
             '   # notebook: embedded copy')


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(keepends=True)}


def k04_cells():
    text = SRC.read_text(encoding="utf-8")
    body = text.split("--- paste as cells below this line ---\n\"\"\"\n", 1)[1]
    parts = re.split(r"(?m)^(# === Cell \d+: .*===)\n", body)
    cells = [(parts[i], parts[i + 1].rstrip("\n")) for i in range(1, len(parts), 2)]
    assert [h.split(":")[0] for h, _ in cells] == [f"# === Cell {i}" for i in range(1, 7)], [h for h, _ in cells]
    h2, c2 = cells[1]
    assert c2.count(CELL2_OLD) == 1, "Cell 2 glob line changed in K04_nli_cache.py; update the builder"
    cells[1] = (h2, c2.replace(CELL2_OLD, CELL2_NEW))
    h4, c4 = cells[3]
    assert c4.count(CELL4_OLD) == 1, "Cell 4 report line changed in K04_nli_cache.py; update the builder"
    cells[3] = (h4, c4.replace(CELL4_OLD, CELL4_NEW))   # additive print only; checks and abort unchanged
    return cells


DIAG_MD = '\n## Anchor diagnostic: implementation defect or genuine difference? (spec §13)\nThe first real run (2026-10-25) failed the two VSE anchors (Wii `[4,3,2,1]` vs paper `[4,4,2]`; elephants `[8,1,1]`\nvs `[9,1]`) while the probe and fp16 checks passed. Spec §13 allows fixing **implementation defects** only and forbids\nchanging the model, templates or config to pass. This cell tests for a defect with a rule the student fixed **before\nany gate result** (handbook §10, 2026-10-26): clean weight load, same label index, same tokens as the canonical slow\nsentencepiece tokenizer, |ΔP_ent| ≤ 0.02 and the same cluster sizes as an independent **transformers 4.46.3** run.\nIf no defect is found and `ALLOW_ANCHOR_DEVIATION` is True, `FORCE_CONTINUE` is set (recorded in the report) and the\ngate is run **unchanged**. If a defect is suspected, nothing is forced and the run stops at Cell 4.\n'
DIAG_CODE = '\nALLOW_ANCHOR_DEVIATION = True   # student decision 2026-10-26, made before any gate result (handbook §10)\nimport json, os, subprocess, sys\nimport anchor_diag\nfrom transformers import AutoModelForSequenceClassification\n_m, LOAD_INFO = AutoModelForSequenceClassification.from_pretrained(CFG.model_id, revision=CFG.revision, output_loading_info=True)\ndel _m\nLOAD_INFO = {k: [str(x) for x in LOAD_INFO.get(k, [])] for k in ("missing_keys", "unexpected_keys", "mismatched_keys")}\nprint("weight load report (this env):", LOAD_INFO)\nSETS = anchor_diag.build_sets()\nCUR = anchor_diag.run_current(SETS, model, tok, CFG, device, cidx)\n\n# independent reference: transformers 4.46.3 in its own process (own install dir, 2nd GPU if present)\nTF4 = "/kaggle/working/tf4"\nsubprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", TF4,\n                "transformers==4.46.3", "tokenizers==0.20.3", "huggingface_hub==0.26.5"], check=True)\njson.dump({"model_id": CFG.model_id, "revision": CFG.revision, "dtype": CFG.dtype, "max_length": CFG.max_length,\n           "batch_size": CFG.batch_size, "sets": {n: s["pairs"] for n, s in SETS.items()}},\n          open("/kaggle/working/anchor_ref_spec.json", "w"))\nenv = dict(os.environ, PYTHONPATH=TF4,   # same downloaded files (bytes are bytes), different library code\n           CUDA_VISIBLE_DEVICES="1" if torch.cuda.device_count() > 1 else "0")\nr = subprocess.run([sys.executable, "/kaggle/working/code/anchor_ref_tf4.py", "/kaggle/working/anchor_ref_spec.json",\n                    "/kaggle/working/anchor_ref_tf4.json"], env=env, capture_output=True, text=True)\nprint(r.stdout[-1500:])\nif r.returncode != 0:\n    print(r.stderr[-4000:])\n    DIAG = {"no_library_defect": False, "issues": ["reference run failed - defect status unknown"], "per_set": {}}\nelse:\n    DIAG = anchor_diag.library_check(SETS, CUR, json.load(open("/kaggle/working/anchor_ref_tf4.json")), LOAD_INFO, cidx)\nfor n, s in SETS.items():\n    print("\\n" + anchor_diag.explain(n, s, CUR[n]["logits"], cidx["entailment"]))\nprint("\\n" + json.dumps({k: DIAG[k] for k in ("no_library_defect", "issues", "per_set") if k in DIAG}, indent=2))\nDIAG["allow_anchor_deviation"] = ALLOW_ANCHOR_DEVIATION\nif DIAG["no_library_defect"] and ALLOW_ANCHOR_DEVIATION:\n    FORCE_CONTINUE = True   # spec §13 defect-free path: explicit, recorded in precache_report.json; gate unchanged\n    DIAG["force_continue_set"] = True\n    print("NO_LIBRARY_DEFECT -> ANCHOR_DEVIATION_ACCEPTED: FORCE_CONTINUE = True (spec §13)")\nelse:\n    DIAG["force_continue_set"] = False\n    print("NOT_FORCED:", DIAG["issues"] or "ALLOW_ANCHOR_DEVIATION is False")\njson.dump(DIAG, open("/kaggle/working/anchor_diagnostic.json", "w"), indent=2)\n'
GUARD = '\n# Probe and fp16 failures are never forced (spec §13: FORCE_CONTINUE is only for a defect-free anchor failure)\nif not (report["probe_ok"] and report["fp16_ok"]):\n    raise SystemExit(f"probe_ok={report[\'probe_ok\']} fp16_ok={report[\'fp16_ok\']}: not forceable - send this output")\nANCHORS_OK = report["wii_ok"] and report["elephants_ok"]\nprint("PRECACHE_OK" if ANCHORS_OK else "PRECACHE_FORCED (anchor deviation recorded, gate unchanged)",\n      {k: report[k] for k in ("wii_ok", "elephants_ok", "probe_ok", "fp16_ok", "force_continue")})\n'


def build():
    blobs = {k: p.read_bytes() for k, p in EMBED.items()}
    hashes = {k: sha(b) for k, b in blobs.items()}
    payload = {k: base64.b64encode(b).decode() for k, b in blobs.items()}
    src_sha = sha(SRC.read_bytes())

    nb = []
    nb.append(md(f"""
# K04 — NLI cache for K01_r2 + Week-1 gate (Kaggle)

**What this does.** Scores every pair of Qwen2.5-VL answers in K01_r2 (500 A-OKVQA items, 62,838 pairs) with
DeBERTa-v2-xlarge-MNLI, saves the logits cache, then runs the **Week-1 gate**: does visual uncertainty `u_vis`
predict wrong answers better than semantic entropy on text answers (`SE_txt`)? (spec §7, pre-registered)

**Run settings.** Accelerator **GPU T4 x2** (K04 uses only the first GPU; **GPU P100** also works), **Internet on** (model download, public; no token).
Start with **Save Version → Save & Run All (Commit)** so it keeps running if your laptop sleeps.
Expected time ≈ 25–40 min *(est.)* (the anchor diagnostic loads the model twice more for the reference run). No dataset to attach: the code and K01_r2 are embedded below.

**Markers to look for:** `HF_HUB_OK`, `EMBED_OK`, `REF_OK`, `NO_LIBRARY_DEFECT` (or `NOT_FORCED`), `PRECACHE_OK` or `PRECACHE_FORCED`, `done 500`, `GATE: …`, `K04_COMPLETE`.\nThe readable result table is printed under the gate cell and saved as `signals_K01.gate_table.md`.
If the pre-cache checks fail the run stops on purpose (spec §13): **do not tune the config**; send the output.

Source cells: `notebooks/K04_nli_cache.py` sha256 `{src_sha}` (copied verbatim, two asserted additions: Cell 2 also globs the embedded copy; Cell 4 prints the check report before its abort test).
Built by `notebooks/build_k04_notebook.py`.
"""))
    nb.append(code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
import importlib.util, sys
import torch, transformers
print("python", sys.version.split()[0], "| torch", torch.__version__, "| transformers", transformers.__version__,
      "| cuda", torch.cuda.is_available())
import subprocess
def _has(mod):   # find_spec("google") alone is true for any google-* namespace package, so test the submodule
    try:
        return importlib.util.find_spec(mod) is not None
    except ModuleNotFoundError:
        return False
for mod, pkg in (("sentencepiece", "sentencepiece"), ("google.protobuf", "protobuf")):   # DeBERTa-v2 tokenizer needs both
    if not _has(mod):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)
for mod in ("sentencepiece", "google.protobuf", "pyarrow", "scipy", "sklearn"):
    print(mod, "OK" if _has(mod) else "MISSING")
import time; T0 = time.time()

# fail fast (seconds, not after 20 min) if Internet is off: the model comes from the Hugging Face hub
import json as _json, urllib.request
try:
    with urllib.request.urlopen("https://huggingface.co/api/models/microsoft/deberta-v2-xlarge-mnli", timeout=30) as r:
        print("HF_HUB_OK, current hub commit of the NLI model:", _json.load(r).get("sha"))
except Exception as e:
    raise SystemExit(f"cannot reach huggingface.co ({e!r}): turn Internet on (Settings -> Internet) and rerun")
assert torch.cuda.is_available(), "turn on the GPU accelerator (Settings -> Accelerator -> GPU T4 x2 or GPU P100)"
"""))
    nb.append(md("## 0. Write the embedded code and K01_r2 (sha256-verified)"))
    nb.append(code(f"""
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
"""))
    titles = {1: "imports + config", 2: "locate inputs", 3: "load data + model",
              4: "pre-cache checks (abort before the full cache, spec §13)",
              5: "full cache with resume (checkpoint every 100)", 6: "sidecar"}
    for i, (head, body) in enumerate(k04_cells(), start=1):
        nb.append(md(f"## K04 Cell {i}: {titles[i]}"))
        nb.append(code(head + "\n" + body))
        if i == 3:
            nb.append(md(DIAG_MD))
            nb.append(code(DIAG_CODE))
        if i == 4:
            nb.append(code(GUARD))
    nb.append(md("""
## Week-1 gate (`code/run_gate.py`, CPU)
Joins K01_r2 with the cache just written, realizes the signals and runs the pre-registered AUROC comparisons
(primary `u_vis` vs `SE_txt`; Table-6 2×2; ablations; 10,000 paired bootstrap resamples, seed 20261018).
Pass rule (directional): point AUROC(`u_vis`) > AUROC(`SE_txt`); the 95% CI is reported.
"""))
    nb.append(code("""
import sys; sys.path.insert(0, "/kaggle/working/code")
import run_gate
try:
    GATE = run_gate.main(["--k01", K01, "--nli", OUT, "--out-dir", "/kaggle/working/gate"])
    GATE_STATUS = GATE["gate_verdict"]
except SystemExit as e:          # STOP / INVALID: not a result, but keep going so the outputs are still bundled
    GATE_STATUS = str(e)
    print("GATE_NOT_A_RESULT:", GATE_STATUS)
"""))
    nb.append(md("## Bundle the outputs"))
    nb.append(code("""
import shutil, glob, os
B = "/kaggle/working/K04_outputs"; os.makedirs(B, exist_ok=True)
for f in [OUT, SIDECAR, "/kaggle/working/precache_report.json", "/kaggle/working/precache_anchors.npz",
          "/kaggle/working/anchor_diagnostic.json", "/kaggle/working/anchor_ref_tf4.json",
          *glob.glob("/kaggle/working/gate/*")]:
    if not os.path.exists(f):
        print("missing (not bundled):", f); continue
    shutil.copy(f, B)
!sha256sum /kaggle/working/K04_outputs/*
shutil.make_archive("/kaggle/working/K04_outputs", "zip", B)
print(f"total runtime {(time.time() - T0) / 60:.1f} min (measured)")
print("K04_COMPLETE | gate:", GATE_STATUS)
"""))
    doc = {"cells": nb, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                     "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    OUT.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print("wrote", OUT, sha(OUT.read_bytes()))
    for k, h in hashes.items():
        print(f"  {h}  {k}")


if __name__ == "__main__":
    build()
