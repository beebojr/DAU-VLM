"""Build the two V4 Track C notebooks (docs/V4_TRACKC_CHECKER_PLAN_2026-11-29.md §3): a second model from another
family (Idefics3-8B-Llama3) checks every stored TRAIN candidate of Qwen. No Qwen pass, no new Qwen answer.

  K24_checker_train_k20set_kaggle.ipynb   TRAIN-K20: 4,087 question-versions, 15,719 candidates
  K24_checker_train_new_kaggle.ipynb      TRAIN-new: 3,815 question-versions, 15,272 candidates

Per question-version: the checker's own short answer (greedy). Per candidate, one pass of
  [user: photo + SHORT + question] [assistant: candidate] [user: "Is this answer correct? Answer yes or no."] [assistant:]
saving the checker's mean log-probability of the candidate (xs1), P(yes) / P(no) at the last position, and the hidden
states there (Llama layers 16, 24). After the loop: LAVE marks of the checker's own answers (contamination check).

  python notebooks/build_k24_checker_notebooks.py
"""
from __future__ import annotations

import base64
import hashlib
import json
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))
import build_k19_self_diagnosis_notebook as K19  # noqa: E402
import build_k20_final_notebook as BK  # noqa: E402
import build_k23_recheck_notebooks as B23  # noqa: E402

CHECKER = "HuggingFaceM4/Idefics3-8B-Llama3"
CLAYERS = [16, 24]
PARTS = {"train_k20set": "K24_checker_train_k20set_kaggle.ipynb", "train_new": "K24_checker_train_new_kaggle.ipynb"}
VERIFY = "Is this answer correct? Answer yes or no."
TIME_GUARD_H = 8.5
JUDGE_GUARD_H = 11.0
MAX_NEW = 8


def header(part):
    n = {"train_k20set": "4,087 question-versions and 15,719 stored answers", "train_new": "3,815 question-versions and 15,272 stored answers"}[part]
    return f"""
# K24 checker ({part}) — V4 Track C: does a second model, from another family, help choose and refuse?

**Why.** V4 Track C (`docs/V4_TRACKC_CHECKER_PLAN_2026-11-29.md`, written before this notebook). Qwen stays the
only model that answers; here a different model (**Idefics3-8B-Llama3**: SigLIP + Llama-3.1, no Qwen part)
judges Qwen's stored answers. **Nothing is fitted here; Qwen is not loaded.**

**This notebook:** {n} (K21's TRAIN). For each question-version the checker gives its own short answer; for
each of Qwen's answers it is asked *"{VERIFY}"*, and we save its yes/no probabilities, how likely it finds
Qwen's answer, and its hidden state. Finally its own answers are marked by LAVE.

**Run settings.** Accelerator **GPU T4 x2**, **Internet on**. No input dataset needed.
**Save Version → Save & Run All (Commit)**. Expected about 3–4 h *(est.)*. Time guards: loop {TIME_GUARD_H} h,
marker {int(JUDGE_GUARD_H)} h; the notebook always saves before Kaggle's 12 h limit. If it says PARTIAL, attach **this
notebook's own** output as input and run again.

**Markers:** `EMBED_OK`, `CHECKER_OK fp16`, `DATA_OK`, `SMOKE_OK`, `ckpt …`, `CHECK_DONE`, `JUDGE_DONE`,
`K24_CHECKER_COMPLETE`. Send back the `K24_checker_{part}_outputs` folder (or connect it to the chat).

Built by `notebooks/build_k24_checker_notebooks.py`.
"""


MODEL_CELL = """
from PIL import Image
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoProcessor

CHECKER = %(CHECKER)r
MAXMEM = {0: "13GiB", 1: "14GiB"}
model = AutoModelForImageTextToText.from_pretrained(CHECKER, torch_dtype=torch.float16, device_map="auto",
                                                    max_memory=MAXMEM, attn_implementation="sdpa").eval()
processor = AutoProcessor.from_pretrained(CHECKER)
processor.image_processor.do_image_splitting = False          # one view per photo (plan §2)
tok = processor.tokenizer
cfg = getattr(model.config, "text_config", model.config)
HID = cfg.hidden_size; n_layers = cfg.num_hidden_layers
assert max(CLAYERS) <= n_layers, (CLAYERS, n_layers)
def _single(ws):
    out = set()
    for w in ws:
        ids = tok.encode(w, add_special_tokens=False)
        if len(ids) == 1:
            out.add(ids[0])
    return out
YES, NO = _single(["yes", " yes", "Yes", " Yes"]), _single(["no", " no", "No", " No"])
assert YES and NO and not (YES & NO), "yes/no are not single tokens - STOP"
e = getattr(model.generation_config, "eos_token_id", None); e = e if isinstance(e, (list, tuple)) else [e]
STOP_IDS = {x for x in [*e, tok.eos_token_id, tok.convert_tokens_to_ids("<end_of_utterance>")] if isinstance(x, int) and x >= 0}
print("CHECKER_OK fp16 |", CHECKER, "| layers", n_layers, "| hidden", HID, "| yes ids", sorted(YES), "| no ids", sorted(NO),
      "| devices", sorted({str(p.device) for p in model.parameters()}))
""" % {"CHECKER": CHECKER}


FEATURE_CELL = """
def conv(question, cand=None, verify=False):
    m = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"{SHORT}\\nQuestion: {question}"}]}]
    if cand is not None:
        m.append({"role": "assistant", "content": [{"type": "text", "text": cand}]})
    if verify:
        m.append({"role": "user", "content": [{"type": "text", "text": VERIFY}]})
    return m

def render(m, gen):
    return processor.apply_chat_template(m, tokenize=False, add_generation_prompt=gen)

def enc(text, image):
    return processor(text=[text], images=[[image]], return_tensors="pt")

def texts(question, cand):
    \"\"\"Prompt text (up to the assistant turn), prompt + candidate, and the full verification conversation.\"\"\"
    t_p = render(conv(question), True)
    t_v = render(conv(question, cand, True), True)
    if t_v.startswith(t_p):
        mid = t_v[len(t_p):]
        k = mid.find(cand)
        assert k >= 0, "candidate not found in the rendered conversation"
        ans = mid[:k + len(cand)]
    else:                                                     # template puts the turn break differently
        start = t_v.find("<end_of_utterance>")
        k = t_v.find(cand, start)
        assert k >= 0, "candidate not found in the rendered conversation"
        t_p = t_v[:k].rstrip(" "); ans = t_v[len(t_p):k + len(cand)]
    return t_p, t_p + ans, t_v

def _ans_logp(logits, ids, n_p):
    L = ids.shape[0]
    if L <= n_p:
        return float("nan"), 0
    lp = F.log_softmax(logits[n_p - 1:L - 1].float(), dim=-1)
    return float(lp.gather(1, ids[n_p:L].unsqueeze(1)).squeeze(1).mean()), int(L - n_p)

@torch.no_grad()
def own_answer(image, question):
    t = time.perf_counter()
    inp = enc(render(conv(question), True), image).to(model.device)
    out = model.generate(**inp, max_new_tokens=MAX_NEW, do_sample=False)
    gen = out[:, inp["input_ids"].shape[1]:]
    a = tok.batch_decode(gen, skip_special_tokens=True)[0].split("\\n")[0].strip()
    trunc = bool(gen.shape[1] >= MAX_NEW and gen[0, -1].item() not in STOP_IDS)
    return a, trunc, round(time.perf_counter() - t, 3)

@torch.no_grad()
def check(image, question, cand):
    t = time.perf_counter()
    t_p, t_f, t_v = texts(question, cand)
    p, f, v = enc(t_p, image), enc(t_f, image), enc(t_v, image)
    n_p, n_f = p["input_ids"].shape[1], f["input_ids"].shape[1]
    ok = bool(torch.equal(f["input_ids"][0, :n_p], p["input_ids"][0]) and torch.equal(v["input_ids"][0, :n_f], f["input_ids"][0]))
    v = v.to(model.device)
    out = model(**v, output_hidden_states=True)
    ids = v["input_ids"][0]; L = ids.shape[0]
    s1, n_a = _ans_logp(out.logits[0][:n_f], ids[:n_f], n_p)
    hs = out.hidden_states
    h = torch.stack([hs[l][0, L - 1].float().cpu() for l in CLAYERS])
    lg = out.logits[0, L - 1].float()
    del out, hs
    pr = torch.softmax(lg, dim=-1)
    py = float(sum(pr[i].item() for i in YES)); pn = float(sum(pr[i].item() for i in NO))
    finite = bool(torch.isfinite(h).all() and torch.isfinite(lg).all() and (n_a == 0 or math.isfinite(s1)))
    xv = math.log(py + 1e-12) - math.log(pn + 1e-12)
    return ({"xs1": s1, "n_answer": n_a, "prefix_ok": ok, "finite": finite, "p_yes": py, "p_no": pn, "xv": xv,
             "n_tokens": int(L), "sec": round(time.perf_counter() - t, 3)}, h.half().numpy())

j0 = JOBS[0]; im0 = picture(j0); q0 = QTEXT[f"{j0['split']}|{j0['item']}"]
a0, tr0, s0 = own_answer(im0, q0)
mt, h = check(im0, q0, j0["cands"][0])
print(f"  {j0['key']}: checker's own answer {a0!r} ({s0}s) | Qwen's answer {j0['cands'][0]!r}: P(yes) {mt['p_yes']:.3f} "
      f"P(no) {mt['p_no']:.3f} | xs1 {mt['xs1']:.3f} | tokens {mt['n_tokens']} | prefix ok {mt['prefix_ok']} | {mt['sec']}s")
assert h.shape == (len(CLAYERS), HID) and mt["prefix_ok"] and mt["finite"], "smoke test failed: STOP and report"
assert mt["p_yes"] + mt["p_no"] > 0.5, "the checker does not answer yes/no to the verification question: STOP and report"
print("SMOKE_OK")
"""


LOOP_CELL = """
SHARD_CANDS = 1500
CMETA, OMETA = f"{OUT}/checker.jsonl", f"{OUT}/own.jsonl"
prev = sorted(glob.glob("/kaggle/input/**/checker.jsonl", recursive=True), key=lambda f: -sum(1 for _ in open(f)))
if prev and not os.path.exists(CMETA):
    import shutil; d = os.path.dirname(prev[0])
    for s in glob.glob(f"{d}/chk_*.npz"): shutil.copy(s, OUT)
    shards = {os.path.basename(s) for s in glob.glob(f"{OUT}/chk_*.npz")}
    open(CMETA, "w").writelines([l for l in open(prev[0]) if l.strip() and json.loads(l)["shard"] in shards])
    if os.path.exists(f"{d}/own.jsonl"):
        open(OMETA, "w").writelines([l for l in open(f"{d}/own.jsonl") if l.strip() and json.loads(l)["shard"] in shards])
    print("RESUMED from", prev[0], "| shards", len(shards))
done = set()
if os.path.exists(CMETA):
    for l in open(CMETA):
        try: done.add(json.loads(l)["key"])
        except Exception: pass
k = len(glob.glob(f"{OUT}/chk_*.npz")); crows, orows, hs_ = [], [], []
def flush():
    global k, crows, orows, hs_
    if not crows: return
    name = f"chk_{k:03d}.npz"
    np.savez(f"{OUT}/{name}", ckeys=np.array([c["ckey"] for c in crows]), hchk=np.stack(hs_))
    with open(CMETA, "a") as fh:
        for r in crows: fh.write(json.dumps({**r, "shard": name}) + "\\n")
    with open(OMETA, "a") as fh:
        for r in orows: fh.write(json.dumps({**r, "shard": name}) + "\\n")
    k += 1; crows, orows, hs_ = [], [], []
t1 = time.perf_counter()
for n, j in enumerate(JOBS, start=1):
    if j["key"] in done: continue
    if (time.time() - T0) / 3600 > %(GUARD)s:
        print("TIME_GUARD: stopping the loop"); break
    im = picture(j); q = QTEXT[f"{j['split']}|{j['item']}"]
    try:
        a, tr, so = own_answer(im, q)
    except Exception as ex:  # noqa: BLE001
        a, tr, so = "", False, None; print("own answer failed", j["key"], type(ex).__name__)
    orows.append({"key": j["key"], "own": a, "trunc": tr, "sec": so})
    for ci, c in enumerate(j["cands"]):
        try:
            mt, h = check(im, q, c)
        except FloatingPointError:
            mt, h = {"finite": False, "prefix_ok": True}, np.zeros((len(CLAYERS), HID), np.float16)
        crows.append({"ckey": f"{j['key']}|{ci}", "key": j["key"], "ci": ci, **mt}); hs_.append(h)
    if len(crows) >= SHARD_CANDS: flush()
    if n %% 200 == 0: print(f"ckpt {n}/{len(JOBS)}  {(time.perf_counter() - t1) / 60:.1f} min", flush=True)
flush()
cm = [json.loads(l) for l in open(CMETA)]; om = [json.loads(l) for l in open(OMETA)]
print("CHECK_DONE", len({c["key"] for c in cm}), "of", len(JOBS), "jobs |", len(cm), "answers | own answers", len(om),
      "| non-finite", sum(not c.get("finite", False) for c in cm), "| prefix mismatch", sum(not c.get("prefix_ok", True) for c in cm))
del model; gc.collect(); torch.cuda.empty_cache()
""" % {"GUARD": TIME_GUARD_H}


JUDGE_CELL = BK.K19_LAVE_CLASS + """
JF = f"{OUT}/judge_own.jsonl"
judged = {}
for f in sorted(glob.glob("/kaggle/input/**/judge_own.jsonl", recursive=True)) + ([JF] if os.path.exists(JF) else []):
    for l in open(f):
        try: r = json.loads(l); judged[r["key"]] = r
        except Exception: pass
open(JF, "w").writelines(json.dumps(r) + "\\n" for r in judged.values())
need = [r for r in om if r["key"] not in judged and r["own"]]
lave = LaveFT5Local()
order = sorted(range(len(need)), key=lambda k_: len(need[k_]["own"])); b, s = 8, 0
with open(JF, "a") as fh:
    while s < len(order):
        if (time.time() - T0) / 3600 > %(JGUARD)s:
            print("TIME_GUARD (marker): stopping before Kaggle's 12 h limit; run again with this output attached"); break
        idx = order[s:s + b]
        try:
            ids = lave.generate([lave.build_prompt(need[k_]["own"], REFS[need[k_]["key"].rsplit("|", 1)[0]],
                                                   QTEXT[need[k_]["key"].rsplit("|", 1)[0]]) for k_ in idx])
        except Exception as e:  # noqa: BLE001
            if ("out of memory" not in str(e).lower() and type(e).__name__ != "OutOfMemoryError") or b == 1:
                raise
            b = max(1, b // 2); torch.cuda.empty_cache(); print("OOM -> batch", b); continue
        pos = (ids == lave.tokenizer.eos_token_id).float().argmax(dim=1) - 1
        toks = ids[torch.arange(ids.size(0), device=ids.device), pos].tolist()
        for k_, t_ in zip(idx, toks):
            r_ = lave.tokenizer.decode([t_], clean_up_tokenization_spaces=True).strip()
            rec = {"key": need[k_]["key"], "text": need[k_]["own"], "score": (float(r_) - 1.0) / 2.0 if r_ in ("1", "2", "3") else 0.5,
                   "raw": r_, "unexpected": r_ not in ("1", "2", "3")}
            judged[rec["key"]] = rec; fh.write(json.dumps(rec) + "\\n")
        s += len(idx); fh.flush()
print(f"JUDGE_DONE {len(judged)} | unexpected {sum(r['unexpected'] for r in judged.values())}")
del lave; gc.collect(); torch.cuda.empty_cache()
""" % {"JGUARD": JUDGE_GUARD_H}


FACTS_CELL = """
def med(xs):
    xs = [x for x in xs if x is not None]
    return float(np.median(xs)) if xs else None
jobs_done = len({c["key"] for c in cm})
n_own = sum(1 for r in om if r["own"])
run = {"part": PART, "checker": CHECKER, "jobs": len(JOBS), "jobs_done": jobs_done, "answers": len(cm), "own_answers": len(om),
       "own_marked": len(judged), "minutes": round((time.time() - T0) / 60, 1), "transformers": transformers.__version__,
       "torch": torch.__version__, "sec_check": med([c.get("sec") for c in cm]), "sec_own": med([r.get("sec") for r in om]),
       "median_tokens": med([c.get("n_tokens") for c in cm]), "verify": VERIFY,
       "prefix_mismatch": sum(not c.get("prefix_ok", True) for c in cm), "non_finite": sum(not c.get("finite", False) for c in cm)}
json.dump(run, open(f"{OUT}/k24_meta.json", "w"), indent=1); print(run)
!du -sh {OUT}
ok = jobs_done == len(JOBS) and len(judged) >= n_own
print("K24_CHECKER_COMPLETE" if ok else "K24_CHECKER_PARTIAL: attach this notebook's output as input and run again to finish")
"""


def data_cell():
    """K23's data cell, unchanged (A-OKVQA, references checked against K21's, the photo edits)."""
    nb = json.loads((ROOT / "notebooks" / B23.PARTS["train_new"]).read_text())
    src = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    cell = [s for s in src if "DATA_OK" in s]
    assert len(cell) == 1
    return cell[0]


def build_part(part):
    jobs, refs = B23.part_jobs(part)
    emb = json.dumps({"part": part, "jobs": jobs, "refs": refs}, ensure_ascii=False, sort_keys=True).encode()
    emb_sha = hashlib.sha256(emb).hexdigest()
    pay, hashes = K19.lave_payload()
    for rel in ("code/stress_images.py", "code/quality_v2.py"):
        b = (ROOT / rel).read_bytes(); pay[rel] = base64.b64encode(zlib.compress(b, 9)).decode(); hashes[rel] = hashlib.sha256(b).hexdigest()
    assert hashes["code/stress_images.py"].startswith("be593c2dd8f6") and hashes["code/quality_v2.py"].startswith("30532064f6fb")
    b64 = lambda b: base64.b64encode(zlib.compress(b, 9)).decode()  # noqa: E731
    md, code = K19.md, K19.code
    outdir = f"/kaggle/working/K24_checker_{part}_outputs"
    cells = [
        md(header(part)),
        code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
import importlib.util, subprocess, sys, time, os, json, gc, glob, math, re
T0 = time.time()
need = [p for m, p in (("accelerate", "accelerate"), ("datasets", "datasets")) if importlib.util.find_spec(m) is None]
if need:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=True)
import torch, transformers
import numpy as np
print("installed:", need or "nothing")
print("python", sys.version.split()[0], "| torch", torch.__version__, "| transformers", transformers.__version__,
      "| GPUs", torch.cuda.device_count())
assert torch.cuda.device_count() >= 2, "turn on the GPU accelerator GPU T4 x2 (the fp16 checker needs both GPUs)"
"""),
        md("## 0. Embedded files (zlib + sha256-verified): LAVE code, the damage edits, K21's stored answers"),
        code(f"""
import base64, hashlib, pathlib, zlib
PAYLOAD = {json.dumps(pay)}
HASHES = {json.dumps(hashes)}
for rel, b in PAYLOAD.items():
    data = zlib.decompress(base64.b64decode(b))
    assert hashlib.sha256(data).hexdigest() == HASHES[rel], f"corrupt embed: {{rel}}"
    p = pathlib.Path("/kaggle/working") / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(data)
_EMB = "{b64(emb)}"
_e = zlib.decompress(base64.b64decode(_EMB)); assert hashlib.sha256(_e).hexdigest() == "{emb_sha}", "corrupt embed"
EMB = json.loads(_e); PART = EMB["part"]; REFS = EMB["refs"]
sys.path.insert(0, "/kaggle/working/code")
from stress_images import degrade
from quality_v2 import edit as qedit
CLAYERS = {CLAYERS!r}; MAX_NEW = {MAX_NEW}
SHORT = {json.dumps(K19.SHORT)}
VERIFY = {json.dumps(VERIFY)}
OUT = "{outdir}"; os.makedirs(OUT, exist_ok=True)
JOBS = [{{"key": k, "split": k.split("|")[0], "item": int(k.split("|")[1]), "version": k.split("|")[2], "cands": cs}}
        for k, cs, _g in EMB["jobs"]]
print("EMBED_OK | part", PART, "| jobs", len(JOBS), "| answers", sum(len(j["cands"]) for j in JOBS))
"""),
        md("## 1. The checker: Idefics3-8B-Llama3 in fp16 over both GPUs (one 364-px view per photo)"),
        code(MODEL_CELL),
        md("## 2. A-OKVQA (validation and train), the photos, the references (K23's cell, unchanged)"),
        code(data_cell()),
        md("## 3. The checker's own answer, and one verification pass per Qwen answer"),
        code(FEATURE_CELL),
        md("## 4. The loop: shards of complete question-versions"),
        code(LOOP_CELL),
        md("## 5. LAVE marks of the checker's own answers (contamination check; descriptive)"),
        code(JUDGE_CELL),
        md("## 6. Save run facts"),
        code(FACTS_CELL.replace("{OUT}", outdir)),
    ]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    out = ROOT / "notebooks" / PARTS[part]
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    size = out.stat().st_size
    assert size < 1_000_000, f"Kaggle limit: notebook source must be < 1 MB ({size})"
    print("built", out.name, f"{size / 1e3:.0f} kB", "sha256", hashlib.sha256(out.read_bytes()).hexdigest()[:16], "| embed", emb_sha[:16],
          "| jobs", len(jobs), "| answers", sum(len(x[1]) for x in jobs))
    return out


if __name__ == "__main__":
    for p in (sys.argv[1:] or list(PARTS)):
        build_part(p)
