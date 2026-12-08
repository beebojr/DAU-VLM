"""Build the two V4 step-1 notebooks (docs/V4_PLAN_2026-11-29.md §4): re-check every stored TRAIN candidate with the
yes/no self-verification question appended after the answer, in the same teacher-forced pass as K21's check.

  K23_recheck_train_k20set_kaggle.ipynb   TRAIN-K20 candidates (K21 train_k20set, 15,719) + LAVE re-mark of the
                                          4,087 stored first answers (check 0a)
  K23_recheck_train_new_kaggle.ipynb      TRAIN-new candidates (K21 train_new, 15,272)

No answer is generated: the candidate texts are K21's, embedded. Per candidate one pass of
  prompt + candidate + "<|im_end|>\\n<|im_start|>user\\nIs your answer correct? Answer yes or no.<|im_end|>\\n<|im_start|>assistant\\n"
saving P(yes), P(no) (K15's token sets) at the last position, the hidden states there at layers 12/16/20, and for the
sanity check s1_tf and 64 dimensions of the layer-20 mean over the answer tokens (both must match K21's stored values,
because the suffix comes after them and attention is causal). Nothing is fitted on Kaggle.

  python notebooks/build_k23_recheck_notebooks.py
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

K21_OUT = ROOT / "results/innovation/K21_outputs"
LAYERS = [12, 16, 20]
PARTS = {"train_k20set": "K23_recheck_train_k20set_kaggle.ipynb", "train_new": "K23_recheck_train_new_kaggle.ipynb"}
EXPECTED = {"train_k20set": (4087, 15719), "train_new": (3815, 15272)}
VERIFY = "Is your answer correct? Answer yes or no."
SUFFIX = "<|im_end|>\n<|im_start|>user\n" + VERIFY + "<|im_end|>\n<|im_start|>assistant\n"
TIME_GUARD_H = 8.5
JUDGE_GUARD_H = 11.0
N_SANITY = 64


def part_jobs(part):
    """K21's jobs of this part in K21's order, each with its candidate texts in candidate order."""
    d = K21_OUT / part
    jobs = [json.loads(l) for l in open(d / "jobs.jsonl") if l.strip()]
    cands = {}
    for l in open(d / "cands.jsonl"):
        if l.strip():
            c = json.loads(l); cands.setdefault(c["key"], []).append(c)
    out = []
    for j in jobs:
        cs = sorted(cands.get(j["key"], []), key=lambda c: c["ci"])
        if not cs:
            continue
        assert [c["ci"] for c in cs] == list(range(len(cs))), j["key"]
        out.append([j["key"], [c["text"] for c in cs], bool(j.get("a0_given"))])
    refs = json.load(open(d / "items_refs.json"))["refs"]
    n_j, n_c = len(out), sum(len(x[1]) for x in out)
    assert (n_j, n_c) == EXPECTED[part], (part, n_j, n_c)
    return out, refs


def header(part):
    what = {"train_k20set": "K21's TRAIN-K20 answers (15,719) and a fresh mark for its 4,087 stored first answers",
            "train_new": "K21's TRAIN-new answers (15,272)"}[part]
    return f"""
# K23 re-check ({part}) — V4 step 1: does asking Qwen "is your answer correct?" improve the self-check?

**Why.** V4 Track B (`docs/V4_PLAN_2026-11-29.md` §4, written before this notebook): add a yes/no
self-verification to the existing check, in the **same pass**, and test on TRAIN only whether it adds right answers.
**Nothing is fitted here and no new answer is generated.**

**This notebook:** {what}. For each stored answer: one pass of question + photo + answer + the question
*"{VERIFY}"*, saving how much Qwen says yes vs no, its hidden state at that point, and two values used to confirm the
stored check features are unchanged.

**Run settings.** Accelerator **GPU T4 x2**, **Internet on**. No input dataset needed.
**Save Version → Save & Run All (Commit)**. Expected about 3 h *(est.)*. A time guard stops the loop at
{TIME_GUARD_H} h{', the marker at ' + str(int(JUDGE_GUARD_H)) + ' h' if part == 'train_k20set' else ''}, and the notebook always
saves before Kaggle's 12 h limit. If it says PARTIAL, attach **this notebook's own** output as input and run again.

**Markers:** `EMBED_OK`, `QWEN_OK fp16`, `DATA_OK`, `SMOKE_OK`, `ckpt …`, `RECHECK_DONE`,{' `JUDGE_DONE`,' if part == 'train_k20set' else ''}
`K23_RECHECK_COMPLETE`. Send back the `K23_recheck_{part}_outputs` folder **as one zip**.

Built by `notebooks/build_k23_recheck_notebooks.py`.
"""


def build_part(part):
    jobs, refs = part_jobs(part)
    rejudge = part == "train_k20set"
    emb = json.dumps({"part": part, "jobs": jobs, "refs": refs, "rejudge": rejudge}, ensure_ascii=False, sort_keys=True).encode()
    emb_sha = hashlib.sha256(emb).hexdigest()
    pay, hashes = K19.lave_payload()
    for rel in ("code/stress_images.py", "code/quality_v2.py"):
        b = (ROOT / rel).read_bytes(); pay[rel] = base64.b64encode(zlib.compress(b, 9)).decode(); hashes[rel] = hashlib.sha256(b).hexdigest()
    assert hashes["code/stress_images.py"].startswith("be593c2dd8f6") and hashes["code/quality_v2.py"].startswith("30532064f6fb")
    b64 = lambda b: base64.b64encode(zlib.compress(b, 9)).decode()  # noqa: E731
    md, code = K19.md, K19.code
    outdir = f"/kaggle/working/K23_recheck_{part}_outputs"

    cells = [
        md(header(part)),
        code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
import importlib.util, subprocess, sys, time, os, json, gc, glob, math, re
T0 = time.time()
need = [p for m, p in (("qwen_vl_utils", "qwen-vl-utils"), ("accelerate", "accelerate"), ("datasets", "datasets"))
        if importlib.util.find_spec(m) is None]
if need:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=True)
import torch, transformers
import numpy as np
print("installed:", need or "nothing")
print("python", sys.version.split()[0], "| torch", torch.__version__, "| transformers", transformers.__version__,
      "| GPUs", torch.cuda.device_count())
assert torch.cuda.device_count() >= 2, "turn on the GPU accelerator GPU T4 x2 (fp16 Qwen needs both GPUs)"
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
EMB = json.loads(_e); PART = EMB["part"]; REJUDGE = EMB["rejudge"]; REFS = EMB["refs"]
sys.path.insert(0, "/kaggle/working/code")
from stress_images import degrade
from quality_v2 import edit as qedit
LAYERS = {LAYERS!r}; IMG_LAYERS = [8]; IMG_LAYER = 8; N_SANITY = {N_SANITY}
SHORT = {json.dumps(K19.SHORT)}
PROMPT_Q = {json.dumps(K19.PROMPT_Q)}
MAX_NEW_TOKENS = 8
VERIFY = {json.dumps(VERIFY)}
SUFFIX = {json.dumps(SUFFIX)}
OUT = "{outdir}"; os.makedirs(OUT, exist_ok=True)
JOBS = [{{"key": k, "split": k.split("|")[0], "item": int(k.split("|")[1]), "version": k.split("|")[2], "cands": cs, "a0_given": g}}
        for k, cs, g in EMB["jobs"]]
print("EMBED_OK | part", PART, "| jobs", len(JOBS), "| answers", sum(len(j["cands"]) for j in JOBS), "| re-mark first answers", REJUDGE)
"""),
        md("## 1. Qwen2.5-VL-7B-Instruct in fp16 over both GPUs (K16's loader and numerics guard)"),
        code(BK.K19_MODEL_CELL),
        md("## 2. A-OKVQA (validation and train), the photos, the references"),
        code("""
import ast
from datasets import load_dataset
VAL = load_dataset("HuggingFaceM4/A-OKVQA", split="validation"); TRN = load_dataset("HuggingFaceM4/A-OKVQA", split="train")
DS = {"partA": VAL, "partB": VAL, "fresh": TRN, "new": TRN, "fresh2": TRN}
def parse_refs(x):                                      # K01_r2 / K06 helper
    if isinstance(x, (list, tuple)): return [str(t) for t in x]
    if isinstance(x, str):
        s = x.strip()
        try: return [str(t) for t in ast.literal_eval(s)]
        except Exception:
            try: return [str(t) for t in json.loads(s)]
            except Exception: return [t.strip().strip("'\\"") for t in s.strip("[]").split(",") if t.strip()]
    return []
QTEXT = {}
for j in JOBS:
    g = f"{j['split']}|{j['item']}"
    if g not in QTEXT:
        row = DS[j["split"]][j["item"]]; QTEXT[g] = row["question"]
        assert parse_refs(row["direct_answers"]) == REFS[g], f"references differ from K21's for {g}: STOP and report"
EDIT = {"blur": lambda im, i: degrade(im, "blur", i), "occlude": lambda im, i: degrade(im, "occlude", i),
        "lowlight": lambda im, i: degrade(im, "lowlight", i), "blur05": lambda im, i: qedit(im, "blur_05", i),
        "occ025": lambda im, i: qedit(im, "occ_025_rand", i), "dark060": lambda im, i: qedit(im, "dark_060_3", i)}
def picture(j):
    im = DS[j["split"]][j["item"]]["image"]
    return im if j["version"] == "clean" else EDIT[j["version"]](im, j["item"])
print("DATA_OK | questions", len(QTEXT), "| references match K21's")
"""),
        md("## 3. K19's prompt and teacher forcing, plus the yes/no question after the answer (same pass)"),
        code(BK.K19_FEATURE_CELL + """
def _tf_inputs_v(image, question, cand):
    m = _msgs(image, question)
    text = processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
    ii, vi = process_vision_info(m)
    p = processor(text=[text], images=ii, videos=vi, return_tensors="pt")
    f = processor(text=[text + cand], images=ii, videos=vi, return_tensors="pt")
    v = processor(text=[text + cand + SUFFIX], images=ii, videos=vi, return_tensors="pt")
    n_p, n_f = p["input_ids"].shape[1], f["input_ids"].shape[1]
    ok = bool(torch.equal(f["input_ids"][0, :n_p], p["input_ids"][0]) and torch.equal(v["input_ids"][0, :n_f], f["input_ids"][0]))
    return v.to(model.device), n_p, n_f, ok

@torch.no_grad()
def recheck(image, question, cand):
    \"\"\"One pass of prompt + candidate + SUFFIX: P(yes), P(no) at the last position, hidden states there (LAYERS),
    and for the sanity check s1_tf and the layer-20 mean over the candidate's tokens (first N_SANITY dims).\"\"\"
    t = time.perf_counter()
    inp, n_p, n_f, ok = _tf_inputs_v(image, question, cand)
    out = model(**inp, output_hidden_states=True)
    ids = inp["input_ids"][0]; L = ids.shape[0]
    s1, n_a = _ans_logp(out.logits[0][:n_f], ids[:n_f], n_p)
    hs = out.hidden_states
    hver = torch.stack([hs[l][0, L - 1].float().cpu() for l in LAYERS])
    m20 = (hs[20][0, n_p:n_f].float().mean(0) if n_a > 0 else hs[20][0, n_p - 1].float()).cpu()[:N_SANITY]
    lg = out.logits[0, L - 1].float()
    del out, hs
    pr = torch.softmax(lg, dim=-1)
    py = float(sum(pr[i].item() for i in YES)); pn = float(sum(pr[i].item() for i in NO))
    finite = bool(torch.isfinite(hver).all() and torch.isfinite(lg).all() and (n_a == 0 or math.isfinite(s1)))
    v = math.log(py + 1e-12) - math.log(pn + 1e-12)
    return ({"s1_tf_v": s1, "n_answer": n_a, "prefix_ok": ok, "finite": finite, "p_yes": py, "p_no": pn, "v": v,
             "sec": round(time.perf_counter() - t, 3)}, hver.half().numpy(), m20.numpy().astype(np.float32))

j0 = JOBS[0]; im0 = picture(j0); q0 = QTEXT[f"{j0['split']}|{j0['item']}"]
mt, h, m20 = recheck(im0, q0, j0["cands"][0])
print(f"  {j0['key']}: answer {j0['cands'][0]!r} | P(yes) {mt['p_yes']:.3f} P(no) {mt['p_no']:.3f} | s1_tf {mt['s1_tf_v']:.3f} | prefix ok {mt['prefix_ok']} | {mt['sec']}s")
assert h.shape == (len(LAYERS), HID) and m20.shape == (N_SANITY,) and mt["prefix_ok"], "smoke test failed: STOP and report"
print("SMOKE_OK")
"""),
        md("## 4. The loop: one pass per stored answer; shards of complete jobs"),
        code("""
SHARD_CANDS = 1500
CMETA = f"{OUT}/recheck.jsonl"
prev = sorted(glob.glob("/kaggle/input/**/recheck.jsonl", recursive=True), key=lambda f: -sum(1 for _ in open(f)))
if prev and not os.path.exists(CMETA):
    import shutil; d = os.path.dirname(prev[0])
    for s in glob.glob(f"{d}/rchk_*.npz"): shutil.copy(s, OUT)
    shards = {os.path.basename(s) for s in glob.glob(f"{OUT}/rchk_*.npz")}
    open(CMETA, "w").writelines([l for l in open(prev[0]) if l.strip() and json.loads(l)["shard"] in shards])
    print("RESUMED from", prev[0], "| shards", len(shards))
done = set()
if os.path.exists(CMETA):
    for l in open(CMETA):
        try: done.add(json.loads(l)["key"])
        except Exception: pass
k = len(glob.glob(f"{OUT}/rchk_*.npz")); crows, hs_, ms_ = [], [], []
def flush():
    global k, crows, hs_, ms_
    if not crows: return
    name = f"rchk_{k:03d}.npz"
    np.savez(f"{OUT}/{name}", ckeys=np.array([c["ckey"] for c in crows]), hver=np.stack(hs_), m20=np.stack(ms_))
    with open(CMETA, "a") as fh:
        for r in crows: fh.write(json.dumps({**r, "shard": name}) + "\\n")
    k += 1; crows, hs_, ms_ = [], [], []
t1 = time.perf_counter(); stopped = False
for n, j in enumerate(JOBS, start=1):
    if j["key"] in done: continue
    if (time.time() - T0) / 3600 > %(GUARD)s:
        stopped = True; print("TIME_GUARD: stopping the loop"); break
    im = picture(j); q = QTEXT[f"{j['split']}|{j['item']}"]
    for ci, c in enumerate(j["cands"]):
        try:
            mt, h, m20 = recheck(im, q, c)
        except FloatingPointError:
            mt, h, m20 = {"finite": False}, np.zeros((len(LAYERS), HID), np.float16), np.zeros(N_SANITY, np.float32)
        crows.append({"ckey": f"{j['key']}|{ci}", "key": j["key"], "ci": ci, **mt}); hs_.append(h); ms_.append(m20)
    if len(crows) >= SHARD_CANDS: flush()
    if n %% 200 == 0: print(f"ckpt {n}/{len(JOBS)}  {(time.perf_counter() - t1) / 60:.1f} min", flush=True)
flush()
cm = [json.loads(l) for l in open(CMETA)]
print("RECHECK_DONE", len({c["key"] for c in cm}), "of", len(JOBS), "jobs |", len(cm), "answers | non-finite", sum(not c.get("finite", False) for c in cm),
      "| prefix mismatch", sum(not c.get("prefix_ok", True) for c in cm))
del model; gc.collect(); torch.cuda.empty_cache()
""" % {"GUARD": TIME_GUARD_H}),
        md("## 5. Fresh LAVE mark for the stored first answers (check 0a; only in the TRAIN-K20 notebook)"),
        code(BK.K19_LAVE_CLASS + """
JF = f"{OUT}/judge_first.jsonl"
judged = {}
if REJUDGE:
    for f in sorted(glob.glob("/kaggle/input/**/judge_first.jsonl", recursive=True)) + ([JF] if os.path.exists(JF) else []):
        for l in open(f):
            try: r = json.loads(l); judged[r["ckey"]] = r
            except Exception: pass
    open(JF, "w").writelines(json.dumps(r) + "\\n" for r in judged.values())
    need = [{"ckey": f"{j['key']}|0", "key": j["key"], "text": j["cands"][0]} for j in JOBS if j["a0_given"] and f"{j['key']}|0" not in judged]
    lave = LaveFT5Local()
    order = sorted(range(len(need)), key=lambda k_: len(need[k_]["text"])); b, s = 8, 0
    with open(JF, "a") as fh:
        while s < len(order):
            if (time.time() - T0) / 3600 > %(JGUARD)s:
                print("TIME_GUARD (marker): stopping before Kaggle's 12 h limit; run again with this output attached"); break
            idx = order[s:s + b]
            try:
                ids = lave.generate([lave.build_prompt(need[k_]["text"], REFS[need[k_]["key"].rsplit("|", 1)[0]],
                                                       QTEXT[need[k_]["key"].rsplit("|", 1)[0]]) for k_ in idx])
            except Exception as e:  # noqa: BLE001
                if ("out of memory" not in str(e).lower() and type(e).__name__ != "OutOfMemoryError") or b == 1:
                    raise
                b = max(1, b // 2); torch.cuda.empty_cache(); print("OOM -> batch", b); continue
            pos = (ids == lave.tokenizer.eos_token_id).float().argmax(dim=1) - 1
            toks = ids[torch.arange(ids.size(0), device=ids.device), pos].tolist()
            for k_, t_ in zip(idx, toks):
                r_ = lave.tokenizer.decode([t_], clean_up_tokenization_spaces=True).strip()
                rec = {"ckey": need[k_]["ckey"], "text": need[k_]["text"], "score": (float(r_) - 1.0) / 2.0 if r_ in ("1", "2", "3") else 0.5,
                       "raw": r_, "unexpected": r_ not in ("1", "2", "3")}
                judged[rec["ckey"]] = rec; fh.write(json.dumps(rec) + "\\n")
            s += len(idx); fh.flush()
    print(f"JUDGE_DONE {len(judged)} | unexpected {sum(r['unexpected'] for r in judged.values())}")
    del lave; gc.collect(); torch.cuda.empty_cache()
""" % {"JGUARD": JUDGE_GUARD_H}),
        md("## 6. Save run facts"),
        code("""
def med(xs):
    xs = [x for x in xs if x is not None]
    return float(np.median(xs)) if xs else None
n_first = sum(j["a0_given"] for j in JOBS)
jobs_done = len({c["key"] for c in cm})
run = {"part": PART, "jobs": len(JOBS), "jobs_done": jobs_done, "answers": len(cm), "first_answers_marked": len(judged),
       "minutes": round((time.time() - T0) / 60, 1), "transformers": transformers.__version__, "torch": torch.__version__,
       "sec_recheck": med([c.get("sec") for c in cm]), "verify": VERIFY, "prefix_mismatch": sum(not c.get("prefix_ok", True) for c in cm),
       "non_finite": sum(not c.get("finite", False) for c in cm)}
json.dump(run, open(f"{OUT}/k23_meta.json", "w"), indent=1); print(run)
!du -sh {OUT}
ok = jobs_done == len(JOBS) and (not REJUDGE or len(judged) >= n_first)
print("K23_RECHECK_COMPLETE" if ok else "K23_RECHECK_PARTIAL: attach this notebook's output as input and run again to finish")
""".replace("{OUT}", outdir)),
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
