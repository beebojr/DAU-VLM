"""Build the three K21 notebooks (docs/K21_DAUVLM_V2_PREDECLARATION.md).

  K21_train_k20set_kaggle.ipynb  TRAIN-K20: K20's 4,087 training question-versions (stored first answers)
  K21_train_new_kaggle.ipynb     TRAIN-new: 545 new A-OKVQA train-split questions x 7 versions (first answers generated)
  K21_test_kaggle.ipynb          TEST-B (Part B x 7, first answers as in K20) then TEST-fresh (545 new questions x 7)

Per question-version: 5 sampled answers (pure sampling, T = 1.0), the distinct candidates, one teacher-forced pass per
candidate (s1_tf; layers 12/16/20 mean over the candidate's tokens; for the first answer also the layer-8 image mean),
TEST first answers also K20's grey and answerability passes; then LAVE for every candidate without a stored label.
Nothing is fitted on Kaggle.

  python notebooks/build_k21_notebooks.py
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

INP = ROOT / "results/innovation/K20_inputs"
K20_GEN = ROOT / "results/innovation/K20_outputs/gen_partB.jsonl"
VERSIONS = BK.VERSIONS
LAYERS = [12, 16, 20]
IMG_LAYER = 8
N_SAMPLES, TEMP, SEED = 5, 1.0, 20261127
PARTS = {"train_k20set": "K21_train_k20set_kaggle.ipynb", "train_new": "K21_train_new_kaggle.ipynb", "test": "K21_test_kaggle.ipynb"}
TIME_GUARD_H = 8.5
JUDGE_GUARD_H = 11.0


def given_jobs(part):
    """Jobs with stored first answers: TRAIN-K20 (part train_k20set) or TEST-B (part test)."""
    J, _ = BK.jobs(INP / "K06b_run1", INP)
    if part == "train_k20set":
        out = [j for j in J if j["split"] in ("fresh", "partA")]
        assert len(out) == 272 + 545 * 7
        return out
    gen = {json.loads(l)["key"]: json.loads(l)["a0"] for l in open(K20_GEN)}
    out = []
    for j in J:
        if j["split"] != "partB":
            continue
        a0 = j["a0"] if j["a0"] is not None else gen[f"partB|{j['item']}|{j['version']}"]
        out.append({**j, "a0": a0})
    assert len(out) == 273 * 7
    return out


def k12_items():
    return sorted(json.loads(l)["item"] for l in open(ROOT / "results/innovation/K12/k12_answers.jsonl"))


def header(part, n_given):
    what = {"train_k20set": "K20's 4,087 training question-versions (first answers stored)",
            "train_new": "545 new A-OKVQA training questions x 7 photo versions (first answers generated here)",
            "test": "the 273 test questions behind 25.3% and 50.9% x 7 versions, then 545 new questions x 7 versions"}[part]
    est = {"train_k20set": "about 4 h", "train_new": "about 5 h", "test": "about 8 h"}[part]
    return f"""
# K21 ({part}) — DAU-VLM v2 data: other answers and their self-check features

**Why.** DAU-VLM v2 adds one remedy: when the first answer is risky and the photo looks fine, Qwen offers other
answers and the self-check keeps the one it trusts most. Rules: `docs/K21_DAUVLM_V2_PREDECLARATION.md`, written before
this notebook. **Nothing is fitted here.**

**This notebook:** {what}. For each: 5 sampled answers, one quick check per distinct answer (hidden states at layers
12/16/20 and word confidence), and the automatic marker (LAVE) for every answer without a stored mark.

**Run settings.** Accelerator **GPU T4 x2**, **Internet on**. No input dataset needed.
**Save Version → Save & Run All (Commit)**. Expected {est} *(est.)*. A time guard stops the answer loop at
{TIME_GUARD_H} h, the marker stops at {JUDGE_GUARD_H:.0f} h, and the notebook always saves before Kaggle's 12 h limit; it still marks what is done; if it says PARTIAL, attach this notebook's output as input and run
again: it continues where it stopped.

**Markers:** `EMBED_OK`, `QWEN_OK fp16`, `DATA_OK`, `SMOKE_OK`, `ckpt …`, `FEATURES_DONE`, `JUDGE_DONE`,
`K21_COMPLETE`. Send back the `K21_{part}_outputs` folder (files one by one is fine).

Built by `notebooks/build_k21_notebooks.py`.
"""


def build_part(part):
    given = given_jobs(part) if part in ("train_k20set", "test") else []
    k12 = k12_items()
    emb = json.dumps({"given": given, "k12": k12, "part": part}, ensure_ascii=False, sort_keys=True).encode()
    emb_sha = hashlib.sha256(emb).hexdigest()
    pay, hashes = K19.lave_payload()
    for rel in ("code/stress_images.py", "code/quality_v2.py"):
        b = (ROOT / rel).read_bytes(); pay[rel] = base64.b64encode(zlib.compress(b, 9)).decode(); hashes[rel] = hashlib.sha256(b).hexdigest()
    assert hashes["code/stress_images.py"].startswith("be593c2dd8f6") and hashes["code/quality_v2.py"].startswith("30532064f6fb")
    b64 = lambda b: base64.b64encode(zlib.compress(b, 9)).decode()  # noqa: E731
    md, code = K19.md, K19.code
    new_splits = {"train_k20set": [], "train_new": ["new"], "test": ["fresh2"]}[part]
    outdir = f"/kaggle/working/K21_{part}_outputs"

    cells = [
        md(header(part, len(given))),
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
        md("## 0. Embedded files (zlib + sha256-verified): LAVE code, the damage edits, the job list"),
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
EMB = json.loads(_e); PART = EMB["part"]; GIVEN = EMB["given"]; K12 = set(EMB["k12"])
sys.path.insert(0, "/kaggle/working/code")
from stress_images import degrade
from quality_v2 import edit as qedit
LAYERS = {LAYERS!r}; IMG_LAYERS = [{IMG_LAYER}]; IMG_LAYER = {IMG_LAYER}
SHORT = {json.dumps(K19.SHORT)}
PROMPT_Q = {json.dumps(K19.PROMPT_Q)}
MAX_NEW_TOKENS = 8; N_SAMPLES = {N_SAMPLES}; TEMP = {TEMP}; SEED = {SEED}
VERSIONS = {json.dumps(VERSIONS)}
NEW_SPLITS = {json.dumps(new_splits)}
OUT = "{outdir}"; os.makedirs(OUT, exist_ok=True)
key = lambda j: f"{{j['split']}}|{{j['item']}}|{{j['version']}}"
print("EMBED_OK | part", PART, "| jobs with stored first answers", len(GIVEN), "| new splits", NEW_SPLITS)
"""),
        md("## 1. Qwen2.5-VL-7B-Instruct in fp16 over both GPUs (K16's loader and numerics guard)"),
        code(BK.K19_MODEL_CELL),
        md("## 2. A-OKVQA (validation and train), the new draw, the job list, the references"),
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
perm = np.random.default_rng(SEED).permutation(len(TRN))
NEW = [int(i) for i in perm if int(i) not in K12][:1090]
DRAW = {"new": sorted(NEW[:545]), "fresh2": sorted(NEW[545:1090])}
assert not (set(DRAW["new"]) & set(DRAW["fresh2"])) and not ((set(DRAW["new"]) | set(DRAW["fresh2"])) & K12)
JOBS = [dict(j, a0_given=True) for j in GIVEN]
for sp in NEW_SPLITS:
    for i in DRAW[sp]:
        q = TRN[i]["question"]
        for v in VERSIONS:
            JOBS.append({"split": sp, "item": i, "version": v, "question": q, "a0": None, "a0_given": False})
bad = [key(j) for j in JOBS if DS[j["split"]][j["item"]]["question"] != j["question"]]
assert not bad, f"{len(bad)} questions differ from the dataset (first {bad[:3]}): STOP and report"
REFS = {f"{j['split']}|{j['item']}": parse_refs(DS[j["split"]][j["item"]]["direct_answers"]) for j in JOBS}
assert all(len(r) >= 1 for r in REFS.values()), "empty references: STOP and report"
json.dump({"part": PART, "train_len": len(TRN), "draw": DRAW, "refs": REFS}, open(f"{OUT}/items_refs.json", "w"))
EDIT = {"blur": lambda im, i: degrade(im, "blur", i), "occlude": lambda im, i: degrade(im, "occlude", i),
        "lowlight": lambda im, i: degrade(im, "lowlight", i), "blur05": lambda im, i: qedit(im, "blur_05", i),
        "occ025": lambda im, i: qedit(im, "occ_025_rand", i), "dark060": lambda im, i: qedit(im, "dark_060_3", i)}
def picture(j):
    im = DS[j["split"]][j["item"]]["image"]
    return im if j["version"] == "clean" else EDIT[j["version"]](im, j["item"])
print("DATA_OK | jobs", len(JOBS), "| train split", len(TRN), "| new", len(DRAW["new"]), "| fresh2", len(DRAW["fresh2"]))
"""),
        md("## 3. K19's prompt, greedy answer and teacher forcing; samples; candidates; the quick check per candidate"),
        code(BK.K19_FEATURE_CELL + """
SAMPLE_MODE = "num_return_sequences"
@torch.no_grad()
def sample_answers(image, question, seed):
    m = _msgs(image, question)
    text = processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
    ii, vi = process_vision_info(m)
    inp = processor(text=[text], images=ii, videos=vi, padding=True, return_tensors="pt").to(model.device)
    kw = dict(max_new_tokens=MAX_NEW_TOKENS, do_sample=True, temperature=TEMP, top_k=0, top_p=1.0,
              logits_processor=LogitsProcessorList([FiniteGuard()]))
    global SAMPLE_MODE
    if SAMPLE_MODE == "num_return_sequences":
        try:
            torch.manual_seed(seed)
            out = model.generate(**inp, num_return_sequences=N_SAMPLES, **kw)
        except FloatingPointError:
            raise
        except Exception as e:  # noqa: BLE001  (pre-declared fallback: the same prompt 5 times in one batch)
            print("num_return_sequences failed:", type(e).__name__, str(e)[:200], "-> batch of", N_SAMPLES); SAMPLE_MODE = "batch"
    if SAMPLE_MODE == "batch":
        inp = processor(text=[text] * N_SAMPLES, images=(ii or []) * N_SAMPLES, videos=vi, padding=True, return_tensors="pt").to(model.device)
        torch.manual_seed(seed)
        out = model.generate(**inp, **kw)
    gen = out[:, inp["input_ids"].shape[1]:]
    return [s.split("\\n")[0].strip() for s in processor.batch_decode(gen, skip_special_tokens=True)]

def norm(a):
    a = re.sub(r"[^a-z0-9 ]", " ", (a or "").lower()); a = re.sub(r"\\b(a|an|the)\\b", " ", a)
    return " ".join(a.split())

def candidates(a0, samples):                            # the first answer is always candidate 0 (its spelling kept)
    out, seen = [a0], {norm(a0)}
    for t in samples:
        n = norm(t)
        if t and n and n not in seen:
            seen.add(n); out.append(t)
    return out

@torch.no_grad()
def check(image, question, cand, with_image=False):
    \"\"\"One teacher-forced pass: s1_tf, hidden [len(LAYERS), H] (mean over the candidate's tokens), image mean at layer 8.\"\"\"
    t = time.perf_counter()
    inp, n_p, ok = _tf_inputs(image, question, cand)
    out = model(**inp, output_hidden_states=True)
    ids = inp["input_ids"][0]; L = ids.shape[0]
    s1, n_a = _ans_logp(out.logits[0], ids, n_p)
    hs = out.hidden_states
    hid = torch.stack([(hs[l][0, n_p:L].float().mean(0) if n_a > 0 else hs[l][0, n_p - 1].float()).cpu() for l in LAYERS])
    img = None
    if with_image:
        mask = (ids == IMG_ID)
        img = hs[IMG_LAYER][0][mask.to(hs[IMG_LAYER].device)].float().mean(0).cpu()
    del out, hs
    finite = bool(torch.isfinite(hid).all() and (img is None or torch.isfinite(img).all()) and (n_a == 0 or math.isfinite(s1)))
    return ({"s1_tf": s1, "n_answer": n_a, "prefix_ok": ok, "finite": finite, "sec": round(time.perf_counter() - t, 3)},
            hid.half().numpy(), (img.half().numpy() if img is not None else None))

@torch.no_grad()
def grey_logp(image, question, a0):                     # K20's grey-image pass (TEST first answers only)
    grey = Image.new("RGB", image.size, (128, 128, 128))
    binp, bn_p, _ = _tf_inputs(grey, question, a0)
    return _ans_logp(model(**binp).logits[0], binp["input_ids"][0], bn_p)[0]

j0 = JOBS[0] if JOBS[0]["a0"] is not None else dict(JOBS[0], a0=generate_a0(picture(JOBS[0]), JOBS[0]["question"])[0])
for j in [j0]:
    im = picture(j); smp = sample_answers(im, j["question"], SEED)
    cs = candidates(j["a0"], smp); mt, h, g = check(im, j["question"], cs[0], with_image=True)
    print(f"  {key(j)}: a0 {j['a0']!r} | samples {smp} | candidates {len(cs)} | s1_tf {mt['s1_tf']:.3f} | {mt['sec']}s")
    assert h.shape == (len(LAYERS), HID) and g.shape == (HID,)
GEN_CFG = {k_: getattr(model.generation_config, k_, None) for k_ in ("do_sample", "repetition_penalty", "top_k", "top_p", "temperature")}
print("model generation_config:", GEN_CFG, "| sampling overrides: temperature", TEMP, "top_k 0 top_p 1.0 | mode", SAMPLE_MODE)
print("SMOKE_OK")
"""),
        md("## 4. The loop: first answer (if needed), 5 samples, candidates, one quick check per candidate; shards of complete jobs"),
        code("""
SHARD_CANDS = 1500
JMETA, CMETA = f"{OUT}/jobs.jsonl", f"{OUT}/cands.jsonl"
prev = sorted(glob.glob("/kaggle/input/**/jobs.jsonl", recursive=True), key=lambda f: -sum(1 for _ in open(f)))
if prev and not os.path.exists(JMETA):
    import shutil; d = os.path.dirname(prev[0])
    for s in glob.glob(f"{d}/feat_*.npz"): shutil.copy(s, OUT)
    shards = {os.path.basename(s) for s in glob.glob(f"{OUT}/feat_*.npz")}
    open(JMETA, "w").writelines([l for l in open(prev[0]) if l.strip() and json.loads(l)["shard"] in shards])
    open(CMETA, "w").writelines([l for l in open(f"{d}/cands.jsonl") if l.strip() and json.loads(l)["shard"] in shards])
    print("RESUMED from", prev[0], "| shards", len(shards))
done = set()
if os.path.exists(JMETA):
    for l in open(JMETA):
        try: done.add(json.loads(l)["key"])
        except Exception: pass
k = len(glob.glob(f"{OUT}/feat_*.npz")); jrows, crows, hs, jk, gs = [], [], [], [], []
def flush():
    global k, jrows, crows, hs, jk, gs
    if not jrows: return
    name = f"feat_{k:03d}.npz"
    np.savez(f"{OUT}/{name}", ckeys=np.array([c["ckey"] for c in crows]), hid=np.stack(hs) if hs else np.zeros((0, len(LAYERS), HID), np.float16),
             jkeys=np.array(jk), img=np.stack(gs) if gs else np.zeros((0, HID), np.float16))
    with open(JMETA, "a") as fh:
        for r in jrows: fh.write(json.dumps({**r, "shard": name}) + "\\n")
    with open(CMETA, "a") as fh:
        for r in crows: fh.write(json.dumps({**r, "shard": name}) + "\\n")
    k += 1; jrows, crows, hs, jk, gs = [], [], [], [], []
t1 = time.perf_counter(); stopped = False
for n, j in enumerate(JOBS, start=1):
    kj = key(j)
    if kj in done: continue
    if (time.time() - T0) / 3600 > %(GUARD)s:
        stopped = True; print("TIME_GUARD: stopping the loop; the marker still runs on what is done"); break
    im = picture(j); rec = {"key": kj, "split": j["split"], "item": j["item"], "version": j["version"], "a0_given": j["a0_given"]}
    seed = SEED + (n - 1)                               # pre-declared: 20261127 + job index (0-based, fixed job order)
    try:
        if j["a0"] is None:
            tg = time.perf_counter(); a0, tr = generate_a0(im, j["question"]); rec["sec_gen"] = round(time.perf_counter() - tg, 3); rec["trunc"] = tr
        else:
            a0 = j["a0"]
    except FloatingPointError:
        rec.update(a0=None, failed="non-finite logits in the first answer"); jrows.append(rec); continue
    try:
        ts = time.perf_counter(); smp = sample_answers(im, j["question"], seed); rec["sec_samples"] = round(time.perf_counter() - ts, 3)
    except FloatingPointError:
        smp = []; rec["sample_failed"] = True               # the first answer is still checked
    rec.update(a0=a0, samples=smp, seed=seed, sample_mode=SAMPLE_MODE)
    cs = candidates(a0, smp); rec["n_cands"] = len(cs); s1_first = float("nan")
    for ci, c in enumerate(cs):
        try:
            mt, h, g = check(im, j["question"], c, with_image=(ci == 0))
        except FloatingPointError:
            mt, h, g = {"finite": False}, np.zeros((len(LAYERS), HID), np.float16), (np.zeros(HID, np.float16) if ci == 0 else None)
        crows.append({"ckey": f"{kj}|{ci}", "key": kj, "ci": ci, "text": c, "is_first": ci == 0, **mt}); hs.append(h)
        if ci == 0: s1_first = mt.get("s1_tf", float("nan"))
        if ci == 0: jk.append(kj); gs.append(g)
    if PART == "test":
        tq = time.perf_counter()
        try:
            bl = grey_logp(im, j["question"], a0)
        except FloatingPointError:
            bl = float("nan")
        rec["ve"] = (s1_first - bl) if (bl == bl and s1_first == s1_first) else None
        rec["q"] = answerability(im, j["question"]); rec["sec_ve_q"] = round(time.perf_counter() - tq, 3)
    jrows.append(rec)
    if len(crows) >= SHARD_CANDS: flush()
    if n %% 200 == 0: print(f"ckpt {n}/{len(JOBS)}  {(time.perf_counter() - t1) / 60:.1f} min", flush=True)
flush()
jm = [json.loads(l) for l in open(JMETA)]; cm = [json.loads(l) for l in open(CMETA)]
print("FEATURES_DONE", len(jm), "of", len(JOBS), "jobs |", len(cm), "candidates | failed", sum("failed" in r for r in jm), "| sampling failed", sum(bool(r.get("sample_failed")) for r in jm),
      "| two or more candidates", f"{np.mean([r.get('n_cands', 0) >= 2 for r in jm]):.2f}", "| non-finite", sum(not c.get("finite", False) for c in cm))
del model; gc.collect(); torch.cuda.empty_cache()
""" % {"GUARD": TIME_GUARD_H}),
        md("## 5. The automatic marker (LAVE: official code, Flan-T5-XL, K16's parsing) for every candidate without a stored mark"),
        code(BK.K19_LAVE_CLASS + """
JF = f"{OUT}/judge.jsonl"
prevj = sorted(glob.glob("/kaggle/input/**/judge.jsonl", recursive=True))
judged = {}
for f in prevj + ([JF] if os.path.exists(JF) else []):
    for l in open(f):
        try: r = json.loads(l); judged[r["ckey"]] = r
        except Exception: pass
if prevj and not os.path.exists(JF):
    open(JF, "w").writelines(json.dumps(r) + "\\n" for r in judged.values())
given = {r["key"]: r["a0_given"] for r in jm}
qtext = {key(j): j["question"] for j in JOBS}
need = [c for c in cm if c["ckey"] not in judged and not (c["is_first"] and given.get(c["key"]))]
lave = LaveFT5Local()
order = sorted(range(len(need)), key=lambda k_: len(need[k_]["text"])); b, s = 8, 0
with open(JF, "a") as fh:
    while s < len(order):
        if (time.time() - T0) / 3600 > 11.0:
            print("TIME_GUARD (marker): stopping before Kaggle's 12 h limit; run again with this output attached"); break
        idx = order[s:s + b]
        try:
            ids = lave.generate([lave.build_prompt(need[k_]["text"], REFS[need[k_]["key"].rsplit("|", 1)[0]], qtext[need[k_]["key"]]) for k_ in idx])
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
        s += len(idx)
        fh.flush()
        if s % 2000 < len(idx): print(f"judged {s}/{len(need)}", flush=True)
print(f"JUDGE_DONE {len(judged)} | unexpected {sum(r['unexpected'] for r in judged.values())}")
del lave; gc.collect(); torch.cuda.empty_cache()
"""),
        md("## 6. Save run facts"),
        code("""
def med(xs):
    xs = [x for x in xs if x is not None]
    return float(np.median(xs)) if xs else None
need_left = [c for c in cm if c["ckey"] not in judged and not (c["is_first"] and given.get(c["key"]))]
run = {"part": PART, "jobs": len(JOBS), "jobs_done": len(jm), "candidates": len(cm), "judged": len(judged), "unjudged": len(need_left),
       "minutes": round((time.time() - T0) / 60, 1), "transformers": transformers.__version__, "torch": torch.__version__,
       "sec_check": med([c.get("sec") for c in cm]), "sec_samples": med([r.get("sec_samples") for r in jm]),
       "sec_gen": med([r.get("sec_gen") for r in jm]), "sec_ve_q": med([r.get("sec_ve_q") for r in jm]),
       "mean_candidates": float(np.mean([r.get("n_cands", 0) for r in jm])),
       "generation_config": GEN_CFG, "sample_mode": SAMPLE_MODE, "two_plus_candidates": float(np.mean([r.get("n_cands", 0) >= 2 for r in jm]))}
json.dump(run, open(f"{OUT}/k21_meta.json", "w"), indent=1); print(run)
!du -sh {OUT}
print("K21_COMPLETE" if (len(jm) == len(JOBS) and not need_left) else "K21_PARTIAL: attach this output as input and run again to finish")
""".replace("{OUT}", outdir)),
    ]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    out = ROOT / "notebooks" / PARTS[part]
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    size = out.stat().st_size
    assert size < 1_000_000, f"Kaggle limit: notebook source must be < 1 MB ({size})"
    print("built", out.name, f"{size / 1e3:.0f} kB", "sha256", hashlib.sha256(out.read_bytes()).hexdigest()[:16], "| embed", emb_sha[:16], "| given jobs", len(given))
    return out


if __name__ == "__main__":
    for p in (sys.argv[1:] or list(PARTS)):
        build_part(p)
