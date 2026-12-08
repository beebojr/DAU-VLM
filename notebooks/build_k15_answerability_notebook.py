"""Build notebooks/K15_answerability_kaggle.ipynb (Proposal C, docs/C_VOI_PREDECLARATION.md).

One forward pass of the frozen Qwen2.5-VL-7B per picture, prompt
  "Question: {q}\nCan this question be answered from the image? Answer yes or no:"
q = P(yes) / (P(yes) + P(no)) with the self-check signal's yes/no token sets.
Pictures: Part B validation questions (273) and the fresh K12 questions (545), each clean + K09's blur / occlude /
lowlight (stress_images.degrade). 3,272 passes. Output: k15_answerability.csv.

  python notebooks/build_k15_answerability_notebook.py
"""
from __future__ import annotations

import base64
import hashlib
import json
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_NB = ROOT / "notebooks/K15_answerability_kaggle.ipynb"
PROMPT = "Question: {question}\nCan this question be answered from the image? Answer yes or no:"
CONDS = ("clean", "blur", "occlude", "lowlight")
STRESS_SHA = "be593c2dd8f69662a00f695a4a350e10cae33dbbfe9a875a3ee983a33c4b4555"   # as embedded in K14


def item_lists():
    pb = json.loads((ROOT / "results/stress/partB_items.json").read_text())
    qv = {}
    for c in CONDS[1:]:
        for line in open(ROOT / f"notebooks/runs/K09_{c}/k09_{c}_answers.jsonl"):
            r = json.loads(line); qv.setdefault(r["item"], set()).add(r["question"])
    assert sorted(qv) == sorted(pb) and all(len(v) == 1 for v in qv.values())
    val = [[i, next(iter(qv[i]))] for i in sorted(pb)]
    fr = [json.loads(line) for line in open(ROOT / "results/innovation/K12/k12_answers.jsonl")]
    fresh = sorted([int(r["item"]), r["question"]] for r in fr)
    assert len(val) == 273 and len(fresh) == 545
    return val, fresh


def src(s):
    return [line + "\n" for line in s.strip("\n").split("\n")]


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": src(s)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src(s)}


def build():
    stress = (ROOT / "code/stress_images.py").read_bytes()
    assert hashlib.sha256(stress).hexdigest() == STRESS_SHA, "stress_images.py differs from the copy K09/K14 used"
    val, fresh = item_lists()
    items = json.dumps({"val_partB": val, "fresh": fresh}, ensure_ascii=False, sort_keys=True).encode()
    items_sha = hashlib.sha256(items).hexdigest()
    b64 = lambda b: base64.b64encode(zlib.compress(b, 9)).decode()  # noqa: E731

    cells = [
        md(f"""
# K15 — answerability signal for Proposal C (one pass per picture)

**Why.** K14 confirmed that asking for a new photo when the picture looks damaged helps, but the rule asks almost
every time. Proposal C asks only when it is worth it, using a new question-aware signal: the model's own answer to
"Can this question be answered from the image?". Rules were written before this notebook
(`docs/C_VOI_PREDECLARATION.md`). Nothing is fitted here; `code/c_eval.py` does the analysis afterwards on a computer.

**What it computes.** For 273 validation (Part B) and 545 fresh questions, each as clean + blur + occlusion + low light
(K09's exact edits): q = P(yes) / (P(yes) + P(no)). 3,272 forward passes, no text generation.

**Run settings.** Accelerator **GPU T4 x2**, **Internet on** (downloads the A-OKVQA validation and train splits, about
1 GB). No input dataset needed. **Save Version → Save & Run All (Commit)**. Expected ≈ 1 h *(est.)*. If it stops,
attach this notebook's output as input and run again: it continues where it stopped.
If the validation questions do not match (the cell says `VAL_MISMATCH`), attach the `aokvqa_val` dataset used by K09.

**Markers:** `EMBED_OK`, `QWEN_OK fp16`, `VAL_OK`, `FRESH_OK`, `SMOKE_OK`, `ckpt …/3272`, `ANSWERABILITY_DONE`,
`K15_COMPLETE`. Send back `K15_outputs.zip`.

Built by `notebooks/build_k15_answerability_notebook.py`.
"""),
        code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
import importlib.util, subprocess, sys, time, os, json, gc, glob, math
T0 = time.time()
need = [p for m, p in (("qwen_vl_utils", "qwen-vl-utils"), ("accelerate", "accelerate"), ("datasets", "datasets"))
        if importlib.util.find_spec(m) is None]
if need:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=True)
import torch, transformers
print("installed:", need or "nothing")
print("python", sys.version.split()[0], "| torch", torch.__version__, "| transformers", transformers.__version__,
      "| GPUs", torch.cuda.device_count())
assert torch.cuda.device_count() >= 2, "turn on the GPU accelerator GPU T4 x2 (fp16 Qwen needs both GPUs)"
"""),
        md("## 0. Embedded code and question lists (zlib + sha256-verified)"),
        code(f"""
import base64, hashlib, pathlib, zlib
_STRESS = "{b64(stress)}"
_ITEMS = "{b64(items)}"
_s = zlib.decompress(base64.b64decode(_STRESS)); assert hashlib.sha256(_s).hexdigest() == "{STRESS_SHA}", "corrupt embed"
pathlib.Path("/kaggle/working/code").mkdir(parents=True, exist_ok=True)
pathlib.Path("/kaggle/working/code/stress_images.py").write_bytes(_s)
_i = zlib.decompress(base64.b64decode(_ITEMS)); assert hashlib.sha256(_i).hexdigest() == "{items_sha}", "corrupt embed"
ITEMS = json.loads(_i)
sys.path.insert(0, "/kaggle/working/code")
from stress_images import degrade
PROMPT = {json.dumps(PROMPT)}
CONDS = {list(CONDS)!r}
OUT = "/kaggle/working/K15_outputs"; os.makedirs(OUT, exist_ok=True)
JOBS = [(s, i, c) for s in ("val_partB", "fresh") for i, _ in ITEMS[s] for c in CONDS]
print("EMBED_OK | val", len(ITEMS["val_partB"]), "| fresh", len(ITEMS["fresh"]), "| passes", len(JOBS))
assert len(JOBS) == 3272
"""),
        md("## 1. Qwen2.5-VL-7B-Instruct in fp16 over both GPUs, and the yes/no tokens of the self-check signal"),
        code("""
import numpy as np
import torch.nn.functional as F
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MAXMEM = {0: "13GiB", 1: "14GiB"}
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=torch.float16, device_map="auto",
                                                           max_memory=MAXMEM, attn_implementation="sdpa").eval()
processor = AutoProcessor.from_pretrained(MODEL_ID)
tok = processor.tokenizer
def _ids(ws):
    out = {tok.convert_tokens_to_ids(w) for w in ws}
    return {i for i in out if i is not None and i != tok.unk_token_id}
YES, NO = _ids(["yes", " yes", "Yes", " Yes"]), _ids(["no", " no", "No", " No"])   # K01_r2 selfprompt_yes_prob sets
assert YES and NO, "yes/no not single tokens - STOP"
print("QWEN_OK fp16 | devices", sorted({str(p.device) for p in model.parameters()}), "| yes ids", sorted(YES), "| no ids", sorted(NO))
"""),
        md("## 2. Datasets: A-OKVQA validation (Part B questions) and train (the fresh K12 questions)"),
        code("""
from datasets import load_dataset, load_from_disk
DS = {}
val = load_dataset("HuggingFaceM4/A-OKVQA", split="validation")
bad = [i for i, q in ITEMS["val_partB"] if val[i]["question"] != q]
if bad:
    print("VAL_MISMATCH on", len(bad), "questions with the HF validation split; trying the attached aokvqa_val (K09's)")
    cands = sorted(glob.glob("/kaggle/input/**/aokvqa_val", recursive=True))
    assert cands, "attach the aokvqa_val dataset used by K09, then run again"
    val = load_from_disk(cands[0])
    bad = [i for i, q in ITEMS["val_partB"] if val[i]["question"] != q]
assert not bad, f"validation questions still differ ({len(bad)}): STOP and report"
DS["val_partB"] = val; print("VAL_OK", len(val), "rows | 273 Part B questions match K09")
tr = load_dataset("HuggingFaceM4/A-OKVQA", split="train")
FRESH = sorted(int(x) for x in np.random.default_rng(20261104).choice(len(tr), 545, replace=False))
assert FRESH == [i for i, _ in ITEMS["fresh"]], "fresh draw differs from K12: STOP and report"
bad = [i for i, q in ITEMS["fresh"] if tr[i]["question"] != q]
assert not bad, f"fresh questions differ ({len(bad)}): STOP and report"
DS["fresh"] = tr; print("FRESH_OK", len(tr), "rows | 545 fresh questions match K12")
QTEXT = {s: dict((i, q) for i, q in ITEMS[s]) for s in ITEMS}
"""),
        md("## 3. The answerability pass (no generation; next-token probabilities only)"),
        code("""
@torch.no_grad()
def answerability(image, question):
    m = [{"role": "user", "content": [{"type": "image", "image": image},
                                      {"type": "text", "text": PROMPT.format(question=question)}]}]
    text = processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
    ii, vi = process_vision_info(m)
    inp = processor(text=[text], images=ii, videos=vi, padding=True, return_tensors="pt").to(model.device)
    logits = model(**inp).logits[0, -1].float()
    if not bool(torch.isfinite(logits).all()):
        return None, None, None
    probs = F.softmax(logits, dim=-1)
    py = sum(probs[i].item() for i in YES); pn = sum(probs[i].item() for i in NO)
    return py / (py + pn + 1e-12), max(logits[i].item() for i in YES), max(logits[i].item() for i in NO)

def picture(split, item, cond):
    im = DS[split][item]["image"].convert("RGB")
    return im if cond == "clean" else degrade(im, cond, item)

for s, i, c in JOBS[:3] + JOBS[-3:]:
    q, yl, nl = answerability(picture(s, i, c), QTEXT[s][i])
    print(f"  {s:9s} {i:6d} {c:8s} q={q}")
print("SMOKE_OK")
"""),
        code("""
CKPT = f"{OUT}/k15_answerability.jsonl"
prev = sorted(glob.glob("/kaggle/input/**/k15_answerability.jsonl", recursive=True), key=lambda f: -sum(1 for _ in open(f)))
if prev and not os.path.exists(CKPT):
    ok = []
    for l in open(prev[0]):
        try: ok.append(json.loads(l))
        except Exception: pass
    with open(CKPT, "w") as fh:
        for r in ok: fh.write(json.dumps(r) + "\\n")
    print("RESUMED", len(ok), "rows from", prev[0])
done = set()
if os.path.exists(CKPT):
    for l in open(CKPT):
        try: r = json.loads(l); done.add((r["split"], r["item"], r["cond"]))
        except Exception: pass
t1 = time.perf_counter(); nonfinite = 0
with open(CKPT, "a") as fh:
    for n, (s, i, c) in enumerate(JOBS, start=1):
        if (s, i, c) in done:
            continue
        if (time.time() - T0) / 3600 > 11.0:
            print("TIME_GUARD: stopping; attach this output and run again"); break
        q, yl, nl = answerability(picture(s, i, c), QTEXT[s][i])
        nonfinite += q is None
        fh.write(json.dumps({"split": s, "item": i, "cond": c, "q": q, "yes_logit": yl, "no_logit": nl,
                             "nonfinite": q is None}) + "\\n")
        if n % 200 == 0:
            fh.flush(); print(f"ckpt {n}/{len(JOBS)}  elapsed {(time.perf_counter() - t1) / 60:.1f} min", flush=True)
rows = {}
for l in open(CKPT):
    try: r = json.loads(l); rows[(r["split"], r["item"], r["cond"])] = r
    except Exception: pass
print("ANSWERABILITY_DONE", len(rows), "of", len(JOBS), "| non-finite", sum(r["nonfinite"] for r in rows.values()))
"""),
        md("## 4. Save"),
        code("""
import csv
with open(f"{OUT}/k15_answerability.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["split", "item", "cond", "q", "yes_logit", "no_logit", "nonfinite"])
    w.writeheader()
    for k in JOBS:
        if k in rows: w.writerow(rows[k])
for s in ("val_partB", "fresh"):
    for c in CONDS:
        v = [rows[(s, i, c)]["q"] for i, _ in ITEMS[s] if (s, i, c) in rows and rows[(s, i, c)]["q"] is not None]
        print(f"  mean q  {s:9s} {c:8s} {np.mean(v):.3f}  (n={len(v)})")
meta = {"rows": len(rows), "jobs": len(JOBS), "complete": len(rows) == len(JOBS), "minutes": round((time.time() - T0) / 60, 1),
        "transformers": transformers.__version__, "torch": torch.__version__, "prompt": PROMPT}
json.dump(meta, open(f"{OUT}/k15_meta.json", "w"), indent=1); print(meta)
import shutil; shutil.make_archive("/kaggle/working/K15_outputs", "zip", OUT)
print("K15_COMPLETE" if meta["complete"] else "K15_INCOMPLETE: attach the output and run again")
"""),
    ]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    OUT_NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    print("built", OUT_NB, "sha256", hashlib.sha256(OUT_NB.read_bytes()).hexdigest(), "| items sha256", items_sha[:16])


if __name__ == "__main__":
    build()
