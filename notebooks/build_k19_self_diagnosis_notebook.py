"""Build notebooks/K19_self_diagnosis_kaggle.ipynb (docs/K19_SELF_DIAGNOSIS_PREDECLARATION.md).

Part A: the 1,634 VizWiz photos already answered and judged in K16, K17, K18 (stored a0). Part B: the 2,684 VizWiz val
questions never used, in the order default_rng(20261125).permutation (new a0, answerability q, LAVE label).
For every photo: one teacher-forced pass of prompt + a0 with the photo (hidden states at layers 8-28, positions
P / A / M; image-token means at layers 0, 8, 16; s1_tf) and one with a grey image of the same size (blank_logp).
Also downloads the VizWiz-QualityIssues annotations (sha256-checked) for the problem detector.

  python notebooks/build_k19_self_diagnosis_notebook.py
"""
from __future__ import annotations

import base64
import hashlib
import json
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_NB = ROOT / "notebooks/K19_self_diagnosis_kaggle.ipynb"
INNOV = ROOT / "results/innovation"
RUNS = [("K16", "k16_vizwiz_answers.jsonl"), ("K17", "k17_vizwiz_answers.jsonl"), ("K18_scored", "k18_vizwiz_answers.jsonl")]
LAYERS = [8, 12, 16, 20, 24, 28]
IMG_LAYERS = [0, 8, 16]
SEED_B = 20261125
N_VAL = 4319
QUALITY_URL = "https://vizwiz.cs.colorado.edu/VizWiz_final/image_quality/annotations.zip"
QUALITY_SHA = "98565ce98b24da332d054eafbf877ac6aae50a8e486d033a0ea6f81b315a4875"
SHORT = ("Answer the question with a single short phrase (1-5 words). "
         "Do not explain. Do not write a sentence.")            # K01_r2 / K06b prompt, verbatim
PROMPT_Q = "Question: {question}\nCan this question be answered from the image? Answer yes or no:"   # K15


def used_items():
    """K16, K17, K18 draws exactly as their notebooks made them (1,635 dataset indices)."""
    k16 = sorted(int(x) for x in np.random.default_rng(20261107).choice(N_VAL, 545, replace=False))
    r1 = sorted(set(range(N_VAL)) - set(k16))
    k17 = sorted(r1[int(i)] for i in np.random.default_rng(20261108).choice(len(r1), 545, replace=False))
    r2 = sorted(set(range(N_VAL)) - set(k16) - set(k17))
    k18 = sorted(r2[int(i)] for i in np.random.default_rng(20261109).choice(len(r2), 545, replace=False))
    return k16, k17, k18


def part_a():
    k16, k17, k18 = used_items()
    extras = {}
    for r, _ in RUNS:
        for line in open(INNOV / r / "decision_extras.jsonl"):
            x = json.loads(line); extras[(r, x["item"])] = x["mean_logp"]
    rows = []
    for (r, f), draw in zip(RUNS, (k16, k17, k18)):
        for line in open(INNOV / r / f):
            x = json.loads(line)
            assert x["item"] in set(draw), (r, x["item"])
            rows.append({"set": r[:3], "item": int(x["item"]), "question": x["question"], "a0": x["a0"],
                         "mean_logp": extras[(r, x["item"])]})
    assert len(rows) == 1634 and len({r["item"] for r in rows}) == 1634
    return rows, sorted(set(k16) | set(k17) | set(k18))


def lave_payload():
    """The official LAVE files exactly as K16 embedded them (sha256 kept)."""
    nb = json.loads((ROOT / "notebooks/K16_vizwiz_kaggle.ipynb").read_text())
    s = "".join(nb["cells"][3]["source"])
    pay = json.loads(s.split("PAYLOAD = ", 1)[1].split("\n", 1)[0])
    hs = s.split("HASHES = ", 1)[1]; hs = json.loads(hs[: hs.index("\n}") + 2])
    keep = [k for k in pay if k.startswith("lave/")]
    assert len(keep) == 4, keep
    for k in keep:
        assert hashlib.sha256(zlib.decompress(base64.b64decode(pay[k]))).hexdigest() == hs[k]
    return {k: pay[k] for k in keep}, {k: hs[k] for k in keep}


def src(s):
    return [line + "\n" for line in s.strip("\n").split("\n")]


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": src(s)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src(s)}


def build():
    rows, used = part_a()
    items = json.dumps({"partA": rows, "used": used}, ensure_ascii=False, sort_keys=True).encode()
    items_sha = hashlib.sha256(items).hexdigest()
    pay, hashes = lave_payload()
    b64 = lambda b: base64.b64encode(zlib.compress(b, 9)).decode()  # noqa: E731

    cells = [
        md(f"""
# K19 — self-diagnosis from the model's internal state (real photos)

**Why.** Dr. Ehab asked for a clear improvement with more depth than hand-written rules. Today's real-photo score
reads only what the model *says* (22 passes). K19 saves what the model *internally represents* while it answers
(hidden states), plus a visual-evidence check (is the answer as likely with a grey image?), so that small classifiers
can be trained on a computer afterwards. Rules: `docs/K19_SELF_DIAGNOSIS_PREDECLARATION.md`, written before this
notebook. **Nothing is fitted here.**

**What it does.** Part A: the 1,634 VizWiz photos already answered in K16–K18 (2 passes each, about 45 min est.).
Part B: the 2,684 VizWiz validation questions never used (new answer + 3 passes + judge, about 3–3.5 h est.).
Also downloads the VizWiz quality labels (Chiu et al.) and checks their sha256.

**Run settings.** Accelerator **GPU T4 x2**, **Internet on**. No input dataset needed.
**Save Version → Save & Run All (Commit)**. Expected ≈ 4–5 h *(est.)*. If it stops (time guard at 11 h, or a crash),
attach this notebook's output as input and run again: it continues where it stopped.

**Markers:** `EMBED_OK`, `QWEN_OK fp16`, `DATA_OK`, `QUALITY_OK` (or `QUALITY_DOWNLOAD_FAILED`, which is fine),
`SMOKE_OK`, `ckpt A …/1634`, `PART_A_DONE`, `ckpt B …`, `PART_B_GEN_DONE`, `JUDGE_DONE`, `K19_COMPLETE`.
Send back **everything in the output folder** (`K19_outputs/`: small files plus `hid_*.npz` shards, about 0.7 GB).

Built by `notebooks/build_k19_self_diagnosis_notebook.py`.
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
import numpy as np
print("installed:", need or "nothing")
print("python", sys.version.split()[0], "| torch", torch.__version__, "| transformers", transformers.__version__,
      "| GPUs", torch.cuda.device_count())
assert torch.cuda.device_count() >= 2, "turn on the GPU accelerator GPU T4 x2 (fp16 Qwen needs both GPUs)"
"""),
        md("## 0. Embedded files (zlib + sha256-verified): official LAVE code, the Part A answers and the used-item list"),
        code(f"""
import base64, hashlib, pathlib, zlib
PAYLOAD = {json.dumps(pay)}
HASHES = {json.dumps(hashes)}
for rel, b in PAYLOAD.items():
    data = zlib.decompress(base64.b64decode(b))
    assert hashlib.sha256(data).hexdigest() == HASHES[rel], f"corrupt embed: {{rel}}"
    p = pathlib.Path("/kaggle/working") / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(data)
_ITEMS = "{b64(items)}"
_i = zlib.decompress(base64.b64decode(_ITEMS)); assert hashlib.sha256(_i).hexdigest() == "{items_sha}", "corrupt embed"
EMB = json.loads(_i)
PART_A = EMB["partA"]; USED = set(EMB["used"])
LAYERS = {LAYERS!r}; IMG_LAYERS = {IMG_LAYERS!r}
SHORT = {json.dumps(SHORT)}
PROMPT_Q = {json.dumps(PROMPT_Q)}
MAX_NEW_TOKENS = 8                                      # K06b's length
OUT = "/kaggle/working/K19_outputs"; os.makedirs(OUT, exist_ok=True)
print("EMBED_OK | Part A", len(PART_A), "| used", len(USED), "| layers", LAYERS, "| image layers", IMG_LAYERS)
assert len(PART_A) == 1634 and len(USED) == 1635
"""),
        md("## 1. Qwen2.5-VL-7B-Instruct in fp16 over both GPUs (K16's loader and numerics guard)"),
        code("""
from PIL import Image
import torch.nn.functional as F
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, LogitsProcessor, LogitsProcessorList
from qwen_vl_utils import process_vision_info

class FiniteGuard(LogitsProcessor):                     # K08: raise on NaN / inf logits instead of emitting token 0
    def __call__(self, input_ids, scores):
        if bool(torch.isnan(scores).any() | torch.isposinf(scores).any() | torch.isneginf(scores).all(dim=-1).any()):
            raise FloatingPointError("non-finite logits")
        return scores

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MAXMEM = {0: "13GiB", 1: "14GiB"}
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=torch.float16, device_map="auto",
                                                           max_memory=MAXMEM, attn_implementation="sdpa").eval()
processor = AutoProcessor.from_pretrained(MODEL_ID)
tok = processor.tokenizer; PAD = tok.pad_token_id
IMG_ID = model.config.image_token_id
HID = getattr(model.config, "hidden_size", None) or model.config.text_config.hidden_size
n_layers = model.config.num_hidden_layers if hasattr(model.config, "num_hidden_layers") else model.config.text_config.num_hidden_layers
assert max(LAYERS) <= n_layers, (LAYERS, n_layers)
def _ids(ws):
    o = {tok.convert_tokens_to_ids(w) for w in ws}
    return {i for i in o if i is not None and i != tok.unk_token_id}
YES, NO = _ids(["yes", " yes", "Yes", " Yes"]), _ids(["no", " no", "No", " No"])
assert YES and NO, "yes/no not single tokens - STOP"
e = getattr(model.generation_config, "eos_token_id", None); e = e if isinstance(e, (list, tuple)) else [e]
STOP = {x for x in [*e, PAD, tok.eos_token_id] if x is not None}
print("QWEN_OK fp16 | layers", n_layers, "| image token", IMG_ID, "| hidden", HID, "| devices", sorted({str(p.device) for p in model.parameters()}))
"""),
        md("## 2. VizWiz-VQA val (photos shrunk to a longer side of 640 px, as in K16–K18) and the Part B order"),
        code(f"""
import ast
from datasets import load_dataset
_vw = load_dataset("lmms-lab/VizWiz-VQA", split="val")
assert len(_vw) == {N_VAL}, f"expected {N_VAL} val questions, found {{len(_vw)}}: STOP and report"

def shrink(im):                                         # K16, verbatim
    im = im.convert("RGB"); w, h = im.size; m = max(w, h)
    if m <= 640:
        return im
    s = 640 / m
    return im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)

def parse_refs(x):                                      # K01_r2 helper, verbatim
    if isinstance(x, (list, tuple)): return list(x)
    if isinstance(x, str):
        s = x.strip()
        try: return list(ast.literal_eval(s))
        except Exception:
            try: return list(json.loads(s))
            except Exception:
                return [t.strip().strip("'\\"") for t in s.strip("[]").split(",") if t.strip()]
    return []

QIDS = list(_vw["question_id"]); QTEXT = list(_vw["question"]); CATS = list(_vw["category"])
bad = [r["item"] for r in PART_A if QTEXT[r["item"]] != r["question"]]
assert not bad, f"Part A questions differ from the dataset ({{len(bad)}}): STOP and report"
REST = sorted(set(range(len(_vw))) - USED)
assert len(REST) == {N_VAL} - 1635
PART_B = [REST[int(i)] for i in np.random.default_rng({SEED_B}).permutation(len(REST))]
print("DATA_OK | Part A", len(PART_A), "questions match | Part B", len(PART_B), "never-used questions, first", PART_B[:5])
"""),
        md("## 3. VizWiz-QualityIssues labels (Chiu et al. 2020), only if the file is the one QL used"),
        code(f"""
import urllib.request, zipfile, io
try:
    _z = urllib.request.urlopen("{QUALITY_URL}", timeout=180).read()
    _h = hashlib.sha256(_z).hexdigest()
    assert _h == "{QUALITY_SHA}", f"sha256 differs: {{_h}}"
    _zf = zipfile.ZipFile(io.BytesIO(_z))
    _val = [n for n in _zf.namelist() if n.endswith("val.json")]
    _rows = json.loads(_zf.read(_val[0]))
    _want = set(QIDS)
    _keep = [d for d in _rows if pathlib.Path(d["image"]).stem in _want]
    json.dump(_keep, open(f"{{OUT}}/quality_val_rows.json", "w"))
    print("QUALITY_OK | val.json rows", len(_rows), "| rows for our 4,319 photos", len(_keep))
except Exception as _e:  # noqa: BLE001
    print("QUALITY_DOWNLOAD_FAILED (fine: the labels will be fetched in the browser later):", repr(_e)[:200])
"""),
        md("## 4. Feature passes (no analysis here)"),
        code("""
def _msgs(image, question):                             # K06b / K01_r2 prompt, verbatim
    return [{"role": "user", "content": [{"type": "image", "image": image},
                                         {"type": "text", "text": f"{SHORT}\\nQuestion: {question}"}]}]

@torch.no_grad()
def generate_a0(image, question):                       # K16's greedy generate() for one picture
    m = _msgs(image, question)
    text = processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
    ii, vi = process_vision_info(m)
    inp = processor(text=[text], images=ii, videos=vi, padding=True, return_tensors="pt").to(model.device)
    out = model.generate(**inp, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                         logits_processor=LogitsProcessorList([FiniteGuard()]))
    gen = out[:, inp["input_ids"].shape[1]:]
    text0 = processor.batch_decode(gen, skip_special_tokens=True)[0].split("\\n")[0].strip()
    trunc = bool(gen.shape[1] >= MAX_NEW_TOKENS and gen[0, -1].item() not in STOP)
    return text0, trunc

def _tf_inputs(image, question, a0):
    m = _msgs(image, question)
    text = processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
    ii, vi = process_vision_info(m)
    p = processor(text=[text], images=ii, videos=vi, return_tensors="pt")
    f = processor(text=[text + a0], images=ii, videos=vi, return_tensors="pt")
    n_p = p["input_ids"].shape[1]
    prefix_ok = bool(torch.equal(f["input_ids"][0, :n_p], p["input_ids"][0]))
    return f.to(model.device), n_p, prefix_ok

def _ans_logp(logits, ids, n_p):
    L = ids.shape[0]
    if L <= n_p:
        return float("nan"), 0
    lp = F.log_softmax(logits[n_p - 1:L - 1].float(), dim=-1)
    tok_lp = lp.gather(1, ids[n_p:L].unsqueeze(1)).squeeze(1)
    return float(tok_lp.mean()), int(L - n_p)

@torch.no_grad()
def features(image, question, a0):
    \"\"\"Teacher-forced photo pass (hidden states) + grey-image pass. Returns meta, hid [6,3,H], img [3,H] (fp16).\"\"\"
    t = time.perf_counter()
    inp, n_p, ok = _tf_inputs(image, question, a0)
    out = model(**inp, output_hidden_states=True)
    ids = inp["input_ids"][0]; L = ids.shape[0]
    s1, n_a = _ans_logp(out.logits[0], ids, n_p)
    hs = out.hidden_states
    a_last = L - 1 if n_a > 0 else n_p - 1
    hid = torch.stack([torch.stack([hs[l][0, n_p - 1].float().cpu(), hs[l][0, a_last].float().cpu(),
                                    (hs[l][0, n_p:L].float().mean(0).cpu() if n_a > 0 else hs[l][0, n_p - 1].float().cpu())])
                       for l in LAYERS])
    mask = (ids == IMG_ID).to(hs[0].device)
    img = torch.stack([hs[l][0][mask.to(hs[l].device)].float().mean(0).cpu() for l in IMG_LAYERS])
    t_photo = time.perf_counter() - t; del out, hs
    t = time.perf_counter()
    grey = Image.new("RGB", image.size, (128, 128, 128))
    binp, bn_p, _ = _tf_inputs(grey, question, a0)
    bout = model(**binp)
    blank, _ = _ans_logp(bout.logits[0], binp["input_ids"][0], bn_p)
    t_blank = time.perf_counter() - t; del bout
    finite = bool(torch.isfinite(hid).all() and torch.isfinite(img).all() and (n_a == 0 or (math.isfinite(s1) and math.isfinite(blank))))
    meta = {"n_prompt": int(n_p), "n_answer": n_a, "prefix_ok": ok, "s1_tf": s1, "blank_logp": blank,
            "ve": (s1 - blank) if n_a > 0 else None, "n_image_tokens": int(mask.sum()), "finite": finite,
            "sec_photo": round(t_photo, 3), "sec_blank": round(t_blank, 3)}
    return meta, hid.half().numpy(), img.half().numpy()

@torch.no_grad()
def answerability(image, question):                     # K15's prompt and token sets
    m = [{"role": "user", "content": [{"type": "image", "image": image},
                                      {"type": "text", "text": PROMPT_Q.format(question=question)}]}]
    text = processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
    ii, vi = process_vision_info(m)
    inp = processor(text=[text], images=ii, videos=vi, padding=True, return_tensors="pt").to(model.device)
    lg = model(**inp).logits[0, -1].float()
    if not bool(torch.isfinite(lg).all()):
        return None
    p = torch.softmax(lg, dim=-1)
    py = sum(p[i].item() for i in YES); pn = sum(p[i].item() for i in NO)
    return py / (py + pn + 1e-12)

for r in PART_A[:3]:
    im = shrink(_vw[r["item"]]["image"])
    mt, h, g = features(im, r["question"], r["a0"])
    print(f"  item {r['item']}: a0 {r['a0']!r} | s1_tf {mt['s1_tf']:.3f} vs stored mean_logp {r['mean_logp']:.3f} | "
          f"ve {mt['ve']} | answer tokens {mt['n_answer']} | prefix_ok {mt['prefix_ok']} | {mt['sec_photo']}s + {mt['sec_blank']}s")
    assert h.shape == (len(LAYERS), 3, HID) and g.shape == (len(IMG_LAYERS), HID), (h.shape, g.shape)
print("SMOKE_OK")
"""),
        md("## 5. Shards and checkpoints (a crash loses at most one unsaved shard of 200 photos)"),
        code("""
SHARD = 200
def _resume(part):
    \"\"\"Copy an attached previous output (meta lines + their shards) and return the items already done.\"\"\"
    meta_f = f"{OUT}/meta_{part}.jsonl"
    prev = sorted(glob.glob(f"/kaggle/input/**/meta_{part}.jsonl", recursive=True), key=lambda f: -sum(1 for _ in open(f)))
    if prev and not os.path.exists(meta_f):
        d = os.path.dirname(prev[0]); import shutil
        for s in glob.glob(f"{d}/hid_{part}_*.npz"):
            shutil.copy(s, OUT)
        shards = {os.path.basename(s) for s in glob.glob(f"{OUT}/hid_{part}_*.npz")}
        keep = [l for l in open(prev[0]) if l.strip() and json.loads(l)["shard"] in shards]
        open(meta_f, "w").writelines(keep)
        print("RESUMED", part, len(keep), "photos from", prev[0])
    done = set()
    if os.path.exists(meta_f):
        for l in open(meta_f):
            try: done.add(json.loads(l)["item"])
            except Exception: pass
    return meta_f, done

class Buffer:
    def __init__(self, part, meta_f):
        self.part, self.meta_f, self.rows, self.h, self.g = part, meta_f, [], [], []
        self.k = len(glob.glob(f"{OUT}/hid_{part}_*.npz"))
    def add(self, row, h, g):
        self.rows.append(row); self.h.append(h); self.g.append(g)
        if len(self.rows) >= SHARD: self.flush()
    def flush(self):
        if not self.rows: return
        name = f"hid_{self.part}_{self.k:03d}.npz"
        np.savez(f"{OUT}/{name}", items=np.array([r["item"] for r in self.rows]), hid=np.stack(self.h), img=np.stack(self.g))
        with open(self.meta_f, "a") as fh:
            for r in self.rows: fh.write(json.dumps({**r, "shard": name}) + "\\n")
        self.k += 1; self.rows, self.h, self.g = [], [], []
"""),
        md("## 6. Part A: the 1,634 photos with stored answers (photo pass + grey pass)"),
        code("""
meta_a, done_a = _resume("A")
buf = Buffer("A", meta_a); t1 = time.perf_counter()
for n, r in enumerate(PART_A, start=1):
    if r["item"] in done_a: continue
    if (time.time() - T0) / 3600 > 11.0:
        print("TIME_GUARD: stopping; attach this output and run again"); break
    im = shrink(_vw[r["item"]]["image"])
    mt, h, g = features(im, r["question"], r["a0"])
    buf.add({"set": r["set"], "item": r["item"], "qid": QIDS[r["item"]], "a0": r["a0"], "mean_logp_stored": r["mean_logp"], **mt}, h, g)
    if n % 100 == 0:
        print(f"ckpt A {n}/{len(PART_A)}  {(time.perf_counter() - t1) / 60:.1f} min", flush=True)
buf.flush()
ma = [json.loads(l) for l in open(meta_a)]
print("PART_A_DONE", len(ma), "of", len(PART_A), "| non-finite", sum(not m["finite"] for m in ma),
      "| prefix mismatches", sum(not m["prefix_ok"] for m in ma),
      "| median |s1_tf - stored|", round(float(np.nanmedian([abs(m["s1_tf"] - m["mean_logp_stored"]) for m in ma if m["n_answer"] > 0])), 4))
"""),
        md("## 7. Part B: the never-used questions (new answer, answerability, photo pass + grey pass)"),
        code("""
meta_b, done_b = _resume("B")
buf = Buffer("B", meta_b); t1 = time.perf_counter(); n_new = 0
for n, i in enumerate(PART_B, start=1):
    if i in done_b: continue
    if (time.time() - T0) / 3600 > 11.0:
        print("TIME_GUARD: stopping; attach this output and run again"); break
    ex = _vw[i]; im = shrink(ex["image"]); q = ex["question"]
    tg = time.perf_counter()
    try:
        a0, trunc = generate_a0(im, q)
    except FloatingPointError:
        a0, trunc = None, None
    sec_gen = round(time.perf_counter() - tg, 3)
    if a0 is None:
        buf.add({"set": "NEW", "item": i, "qid": QIDS[i], "a0": None, "finite": False, "gen_failed": True},
                np.zeros((len(LAYERS), 3, HID), np.float16), np.zeros((len(IMG_LAYERS), HID), np.float16)); continue
    tq = time.perf_counter(); qv = answerability(im, q); sec_q = round(time.perf_counter() - tq, 3)
    mt, h, g = features(im, q, a0)
    buf.add({"set": "NEW", "item": i, "qid": QIDS[i], "question": q, "a0": a0, "trunc": trunc, "q": qv,
             "category": CATS[i], "refs": [str(x) for x in parse_refs(list(ex["answers"]))],
             "sec_gen": sec_gen, "sec_q": sec_q, **mt}, h, g)
    n_new += 1
    if n % 100 == 0:
        print(f"ckpt B {n}/{len(PART_B)}  {(time.perf_counter() - t1) / 60:.1f} min", flush=True)
buf.flush()
mb = [json.loads(l) for l in open(meta_b)]
print("PART_B_GEN_DONE", len(mb), "of", len(PART_B), "| failed generations", sum(bool(m.get("gen_failed")) for m in mb),
      "| non-finite", sum(not m["finite"] for m in mb))
assert len(mb) >= 800, "fewer than 800 Part B photos: attach this output and run again (pre-declared minimum)"
del model; gc.collect(); torch.cuda.empty_cache()
"""),
        md("## 8. LAVE labels for the Part B answers (official code, Flan-T5-XL, K16's parsing)"),
        code("""
from transformers import AutoTokenizer, T5ForConditionalGeneration
sys.path.insert(0, "/kaggle/working/lave")
from lave import LaveBase
from lave_ft5 import LaveFT5

class LaveFT5Local(LaveFT5):
    def __init__(self, name="google/flan-t5-xl", device="cuda:0"):
        LaveBase.__init__(self, demos_file="/kaggle/working/lave/data/lave_demos.json",
                          binary_demos_file="/kaggle/working/lave/data/lave_demos_binary.json")
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = T5ForConditionalGeneration.from_pretrained(name, torch_dtype=torch.float16).to(device).eval()

JF = f"{OUT}/judge_B.json"
prevj = sorted(glob.glob("/kaggle/input/**/judge_B.json", recursive=True))
judged = {j["item"]: j for j in json.load(open(prevj[0]))} if prevj else {}
recs = [m for m in mb if m.get("a0") is not None and m["item"] not in judged]
lave = LaveFT5Local()
scores, raws, b, s = {}, {}, 8, 0
order = sorted(range(len(recs)), key=lambda k: len(recs[k]["a0"]))
while s < len(order):
    idx = order[s:s + b]
    try:
        ids = lave.generate([lave.build_prompt(recs[k]["a0"], recs[k]["refs"], recs[k]["question"]) for k in idx])
    except Exception as e:  # noqa: BLE001
        if ("out of memory" not in str(e).lower() and type(e).__name__ != "OutOfMemoryError") or b == 1:
            raise
        b = max(1, b // 2); torch.cuda.empty_cache(); print("OOM -> batch", b); continue
    pos = (ids == lave.tokenizer.eos_token_id).float().argmax(dim=1) - 1
    toks = ids[torch.arange(ids.size(0), device=ids.device), pos].tolist()
    last = [lave.tokenizer.decode([t], clean_up_tokenization_spaces=True).strip() for t in toks]
    sc = [(float(r) - 1.0) / 2.0 if r in ("1", "2", "3") else 0.5 for r in last]
    for k, v, r in zip(idx, sc, last):
        scores[k], raws[k] = float(v), r
    s += len(idx)
for k, r in enumerate(recs):
    judged[r["item"]] = {"item": r["item"], "score": scores[k], "raw": raws[k], "unexpected": raws[k] not in ("1", "2", "3")}
json.dump(list(judged.values()), open(JF, "w"), indent=0)
print(f"JUDGE_DONE {len(judged)} | unexpected {sum(j['unexpected'] for j in judged.values())} | "
      f"mean score {np.mean([j['score'] for j in judged.values()]):.3f}")
del lave; gc.collect(); torch.cuda.empty_cache()
"""),
        md("## 9. Save run facts"),
        code("""
meta = {"partA": len(ma), "partB": len(mb), "partB_target": len(PART_B), "judged": len(judged),
        "minutes": round((time.time() - T0) / 60, 1), "layers": LAYERS, "image_layers": IMG_LAYERS,
        "transformers": transformers.__version__, "torch": torch.__version__,
        "quality_rows": os.path.exists(f"{OUT}/quality_val_rows.json"),
        "sec_per_photo_A": float(np.median([m["sec_photo"] + m["sec_blank"] for m in ma])),
        "sec_gen_B": float(np.median([m["sec_gen"] for m in mb if "sec_gen" in m])) if mb else None}
json.dump(meta, open(f"{OUT}/k19_meta.json", "w"), indent=1); print(meta)
!ls -la /kaggle/working/K19_outputs | head -60
!du -sh /kaggle/working/K19_outputs
print("K19_COMPLETE" if len(mb) == len(PART_B) else "K19_PARTIAL (enough if Part B >= 800): attach the output and run again to finish")
"""),
    ]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    OUT_NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    print("built", OUT_NB, "sha256", hashlib.sha256(OUT_NB.read_bytes()).hexdigest(), "| items sha256", items_sha[:16])


if __name__ == "__main__":
    build()
