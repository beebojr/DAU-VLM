"""Build notebooks/K06_VSE_replication_kaggle.ipynb: paper-faithful VSE replication on A-OKVQA items 600-1144.

Usage (from the project root):  python notebooks/build_k06_vse_rep_notebook.py [LAVE_DIR]

Pre-declared in docs/K06_VSE_replication_PREDECLARATION.md. One configuration, run once:
fp16 Qwen2.5-VL-7B over two T4s (8-bit only if the fp16 smoke test fails) | the question only as prompt |
<= 32 new tokens | greedy a0 + 10 clean samples + 10 samples on 10 fresh noisy views (sigma 20) |
LAVE (official code, Flan-T5-XL) labels a0 | DeBERTa NLI -> Table-6 signals | verdict by code/k06_vse_rep.py.
Embedded files are zlib-compressed and sha256-checked (Kaggle's notebook limit is 1 MB).
"""
from __future__ import annotations

import base64
import hashlib
import json
import pathlib
import sys
import zlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "K06_VSE_replication_kaggle.ipynb"
LAVE_DEFAULT = ROOT.parent / "rc" / "ReCoVERR" / "src" / "modules" / "lave"


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(keepends=True)}


def embeds(lave_dir):
    files = {f"code/{n}": ROOT / "code" / n for n in ("signals.py", "vse.py", "nli.py", "k06_vse_rep.py")}
    files.update({f"lave/{n}": lave_dir / n for n in ("lave.py", "lave_ft5.py", "data/lave_demos.json",
                                                      "data/lave_demos_binary.json")})
    blobs = {k: p.read_bytes() for k, p in files.items()}
    return ({k: hashlib.sha256(b).hexdigest() for k, b in blobs.items()},
            {k: base64.b64encode(zlib.compress(b, 9)).decode() for k, b in blobs.items()})


VARIANT_B = """
### K06b (28 Oct): the same run with K01's short-answer prompt
K06 run 1 showed that with the question alone, Qwen answers in long sentences: 482 of 545 greedy answers and 9,707 of
10,900 samples hit the 32-token limit. The VSE paper's printed samples are short phrases ("wii tennis", "Dirt"), so its
prompt must have asked for short answers. K06b keeps everything from K06 (fp16 Qwen, LAVE labels, items 600–1144, the
same verdict rules) except the prompt and length, which return to K01's: *"Answer the question with a single short
phrase (1-5 words). Do not explain. Do not write a sentence."* and 8 new tokens. Pre-declared in
`docs/K06_VSE_replication_PREDECLARATION.md` (change log, 28 Oct).
"""


def build(lave_dir=LAVE_DEFAULT, variant="a"):
    global OUT
    hashes, payload = embeds(pathlib.Path(lave_dir))
    nb = [md("""
# K06 — paper-faithful VSE replication (A-OKVQA items 600–1144, untouched)

**Why.** Our clean-image numbers match the VSE paper (SE 0.715 vs 0.702), but every number that uses image noise does
not (VSE 0.697 vs 0.783). This run fixes every known difference from the paper **at once** and runs **once** on 545
questions no earlier run has used. Rules and verdict thresholds: `docs/K06_VSE_replication_PREDECLARATION.md`.

| Changed vs K01 | K01_r2/r3 | K06 |
|---|---|---|
| Qwen weights | 4-bit | **fp16** over both T4s (8-bit only if the fp16 smoke test fails) |
| Prompt | "single short phrase (1-5 words) …" + question | **the question only** |
| New tokens | 8 | **32** |
| Right/wrong | VQA accuracy ≥ 0.5 | **LAVE judge** (official code, Flan-T5-XL), correct iff score ≥ 0.5 |
| Questions | 0–499 | **600–1144** |

**Verdict (pre-declared):** REPLICATES if AUROC(VSE) ≥ 0.753 and > SE base · PARTIAL if noise raises SE by ≥ 0.03 ·
otherwise DOES_NOT_REPLICATE · INCOMPLETE below 300 items.

**Run settings.** Accelerator **GPU T4 x2**, **Internet on**, **Add Input → dataset `beebojr/aokvqa-val`**. No token.
**Save Version → Save & Run All (Commit)**. Expected ≈ 6–8 h *(est.)*; generation stops by itself after 9.5 h and the
rest of the notebook still runs on the finished items.

**Markers:** `EMBED_OK`, `QWEN_OK <mode>`, `SMOKE_OK`, `ckpt …/545`, `GEN_DONE`, `JUDGE_DONE`, `NLI_DONE`,
`K06_ANALYZE_OK <verdict>`, `K06_COMPLETE`.

Built by `notebooks/build_k06_vse_rep_notebook.py`.
"""),
          code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
import importlib.util, subprocess, sys, time, os, json, gc
T0 = time.time()
need = [p for m, p in (("bitsandbytes", "bitsandbytes"), ("qwen_vl_utils", "qwen-vl-utils"), ("accelerate", "accelerate"),
                       ("datasets", "datasets"), ("sentencepiece", "sentencepiece")) if importlib.util.find_spec(m) is None]
try:
    import google.protobuf  # noqa: F401  (DeBERTa-v2 tokenizer)
except ModuleNotFoundError:
    need.append("protobuf")
if need:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=True)
import torch, transformers
print("installed:", need or "nothing")
print("python", sys.version.split()[0], "| torch", torch.__version__, "| transformers", transformers.__version__,
      "| GPUs", torch.cuda.device_count())
assert torch.cuda.device_count() >= 2, "turn on the GPU accelerator GPU T4 x2 (fp16 Qwen needs both GPUs)"
"""),
          md("## 0. Embedded code (zlib + sha256-verified): signals layer, K06 analysis, official LAVE code"),
          code(f"""
import base64, hashlib, pathlib, zlib
PAYLOAD = {json.dumps(payload)}
HASHES = {json.dumps(hashes, indent=1)}
for rel, b64 in PAYLOAD.items():
    data = zlib.decompress(base64.b64decode(b64))
    assert hashlib.sha256(data).hexdigest() == HASHES[rel], f"corrupt embed: {{rel}}"
    p = pathlib.Path("/kaggle/working") / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    print(f"{{HASHES[rel][:12]}}  {{len(data):>8}} B  {{p}}")
sys.path.insert(0, "/kaggle/working/code")
import k06_vse_rep as K
OUT = "/kaggle/working/K06_outputs"; os.makedirs(OUT, exist_ok=True)
print("EMBED_OK | items", K.ITEMS[0], "-", K.ITEMS[-1], "| M", K.M, "| T", K.TEMP, "| sigma", K.SIGMA,
      "| max tokens", K.MAX_NEW_TOKENS)
"""),
          md("""
## 1. Qwen2.5-VL-7B-Instruct in fp16 over both GPUs, + A-OKVQA val
The prompt is the question only. Answers keep their full text (whitespace collapsed); a flag records answers that hit
the 32-token limit. `perturb` is K01's function (per-pixel Gaussian, σ on 0–255, clipped), one fresh view per answer.
"""),
          code("""
import numpy as np, ast, glob, shutil
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from qwen_vl_utils import process_vision_info
from datasets import load_from_disk

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MAXMEM = {0: "13GiB", 1: "14GiB"}

def load_qwen(mode):
    kw = dict(device_map="auto", max_memory=MAXMEM, attn_implementation="sdpa")
    if mode == "fp16":
        return Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=torch.float16, **kw).eval()
    bnb = BitsAndBytesConfig(load_in_8bit=True)
    return Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_ID, quantization_config=bnb,
                                                              torch_dtype=torch.float16, **kw).eval()

# Run 2 (28 Oct): if a previous K06 run's answers are attached as input (Add Input -> your K06 notebook's output),
# they are reused byte-for-byte and Qwen is not loaded again (run 1 finished generation, then the judge cell failed).
prev = sorted(glob.glob("/kaggle/input/**/k06_answers.jsonl", recursive=True))
REUSE = False
if prev:
    lines = open(prev[0]).read().splitlines()
    if len(lines) == len(K.ITEMS):
        shutil.copy(prev[0], f"{OUT}/k06_answers.jsonl"); REUSE = True
        print("ANSWERS_REUSED", prev[0], len(lines), "items, sha256", hashlib.sha256(open(prev[0], "rb").read()).hexdigest())
    else:
        print("previous answers found but incomplete:", len(lines), "-> generating again")
processor = AutoProcessor.from_pretrained(MODEL_ID)
PAD = processor.tokenizer.pad_token_id
MODE = "fp16 (reused run 1 answers)" if REUSE else "fp16"
if not REUSE:
    model = load_qwen(MODE)
    print("QWEN_OK", MODE, "| devices", sorted({str(p.device) for p in model.parameters()}))

cands = sorted(glob.glob("/kaggle/input/**/aokvqa_val", recursive=True))
assert cands, "add the dataset beebojr/aokvqa-val as an input (Add Input -> Datasets)"
ds = load_from_disk(cands[0]); print("dataset:", cands[0], len(ds)); assert len(ds) == 1145, len(ds)

def parse_refs(x):                                     # K01_r2 helper, verbatim
    if isinstance(x, (list, tuple)): return list(x)
    if isinstance(x, str):
        s = x.strip()
        try: return list(ast.literal_eval(s))
        except Exception:
            try: return list(json.loads(s))
            except Exception:
                return [t.strip().strip("'\\"") for t in s.strip("[]").split(",") if t.strip()]
    return []

def perturb(image, sigma=20, rng=None):                # K01_r2 helper, verbatim
    rng = rng or np.random.default_rng(0)
    arr = np.asarray(image).astype(np.float32) + rng.normal(0, sigma, np.asarray(image).shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype("uint8"))

def _msgs(image, question):                             # K06: the question only (no answer-format instruction)
    return [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": question}]}]

def _inputs(images, question):
    ms = [_msgs(im, question) for im in images]
    texts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in ms]
    ii, vi = process_vision_info(ms)
    return processor(text=texts, images=ii, videos=vi, padding=True, return_tensors="pt").to(model.device)

@torch.no_grad()
def generate(images, question, sample):
    inp = _inputs(list(images), question)
    kw = dict(do_sample=True, temperature=K.TEMP) if sample else dict(do_sample=False)
    out = model.generate(**inp, max_new_tokens=K.MAX_NEW_TOKENS, **kw)
    gen = out[:, inp["input_ids"].shape[1]:]
    texts = [" ".join(s.split()) for s in processor.batch_decode(gen, skip_special_tokens=True)]
    full = gen.shape[1] >= K.MAX_NEW_TOKENS              # truncated = used all 32 tokens without a stop token
    trunc = [bool(full and t not in STOP) for t in gen[:, -1].tolist()]
    return texts, trunc

def stop_ids(m):
    e = getattr(getattr(m, "generation_config", None), "eos_token_id", None)
    e = e if isinstance(e, (list, tuple)) else [e]
    return {x for x in [*e, PAD, processor.tokenizer.eos_token_id] if x is not None}
STOP = stop_ids(model) if not REUSE else set()
"""),
          md("""
## 2. Smoke test on dev items 500–504 (never analysed)
Pre-declared: if fp16 raises, or more than 1 of the first 10 answers is empty, reload in 8-bit and say so.
"""),
          code("""
def smoke():
    answers = []
    for i in K.SMOKE:
        ex = ds[i]
        a0, _ = generate([ex["image"]], ex["question"], sample=False)
        s, _ = generate([ex["image"]], ex["question"], sample=True)
        answers += [a0[0], s[0]]
        print(f"  item {i}: {ex['question']!r} -> greedy {a0[0]!r} | sampled {s[0]!r}")
    return answers

if REUSE:
    ok = True; print("smoke test skipped: answers reused from run 1 (its smoke test passed in fp16)")
else:
  try:
    sm = smoke(); ok = sum(not a for a in sm) <= 1
  except Exception as e:  # noqa: BLE001
    print("fp16 smoke test raised:", repr(e)[:300]); ok = False
if not ok:
    del model; gc.collect(); torch.cuda.empty_cache()
    MODE = "int8"; model = load_qwen(MODE); STOP = stop_ids(model)
    print("FALLBACK to 8-bit (pre-declared)"); sm = smoke()
    assert sum(not a for a in sm) <= 1, "8-bit smoke test failed too: STOP and report"
print("SMOKE_OK", MODE)
"""),
          md("""
## 3. Generate (items 600–1144; checkpoint every item; time guard 9.5 h)
Per item: greedy a0 on the clean image · 10 samples (T = 1.0) on the clean image · 10 fresh noisy views (σ = 20), one
sample each. Seeds: `torch.manual_seed(SEED + i)`, views from `np.random.default_rng([SEED, i])`.
"""),
          code("""
CKPT = f"{OUT}/k06_answers.jsonl"
done = {json.loads(l)["item"] for l in open(CKPT)} if os.path.exists(CKPT) else set()
t0 = time.perf_counter(); stopped_early = False
for n, i in enumerate(K.ITEMS, start=1):
    if REUSE or i in done:
        continue
    if (time.time() - T0) / 3600 > K.GEN_TIME_GUARD_H:
        stopped_early = True; print(f"TIME_GUARD: stopping generation at item {i}"); break
    ex = ds[i]; img, q = ex["image"], ex["question"]
    torch.manual_seed(K.SEED + i)
    a0, t_a0 = generate([img], q, sample=False)
    clean, t_clean = generate([img] * K.M, q, sample=True)
    rng = np.random.default_rng([K.SEED, i])
    views = [perturb(img, K.SIGMA, rng) for _ in range(K.M)]
    noisy, t_noisy = generate(views, q, sample=True)
    rec = {"item": i, "question": q, "refs": [str(x) for x in parse_refs(ex["direct_answers"])],
           "a0": a0[0], "clean_sampled": clean, "noisy_sampled": noisy,
           "trunc": {"a0": t_a0[0], "clean": sum(t_clean), "noisy": sum(t_noisy)}}
    with open(CKPT, "a") as fh:
        fh.write(json.dumps(rec) + "\\n")
    if n % 25 == 0:
        el = (time.perf_counter() - t0) / 60
        print(f"ckpt {n}/{len(K.ITEMS)}  elapsed {el:.1f} min", flush=True)
recs = [json.loads(l) for l in open(CKPT)]
r0 = recs[0]
print("example:", r0["question"], "| a0:", r0["a0"], "| clean:", r0["clean_sampled"][:3], "| noisy:", r0["noisy_sampled"][:3])
print(f"GEN_DONE {len(recs)} items | stopped_early {stopped_early} | truncated a0 {sum(r['trunc']['a0'] for r in recs)}"
      f" | truncated samples {sum(r['trunc']['clean'] + r['trunc']['noisy'] for r in recs)} of {len(recs) * 2 * K.M}")
GEN_MIN = (time.time() - T0) / 60
if not REUSE:
    del model; gc.collect(); torch.cuda.empty_cache()
"""),
          md("""
## 4. Label a0 with the official LAVE code (Flan-T5-XL, as validated in R04)
Same class and settings as R04's judge: official prompt, demos and score parsing; only the model is Flan-T5-XL (fp16).
Batch halves automatically on out-of-memory.
"""),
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

lave = LaveFT5Local()
scores, raws, b, s = {}, {}, 8, 0
order = sorted(range(len(recs)), key=lambda k: len(recs[k]["a0"]))
while s < len(order):
    idx = order[s:s + b]
    try:
        prompts = [lave.build_prompt(recs[k]["a0"], recs[k]["refs"], recs[k]["question"]) for k in idx]
        ids = lave.generate(prompts)
    except Exception as e:  # noqa: BLE001
        if ("out of memory" not in str(e).lower() and type(e).__name__ != "OutOfMemoryError") or b == 1:
            raise
        b = max(1, b // 2); torch.cuda.empty_cache(); print("OOM -> batch", b); continue
    # Official LaveFT5.postprocess logic (token before EOS -> '1'/'2'/'3' -> (r - 1) / 2; anything else -> '2'),
    # decoded one token at a time: under transformers 5, batch_decode() on a 1-D tensor returns a single string, so
    # the official postprocess and run 1's parsing silently dropped all but one item per batch (run 1 KeyError).
    pos = (ids == lave.tokenizer.eos_token_id).float().argmax(dim=1) - 1
    toks = ids[torch.arange(ids.size(0), device=ids.device), pos].tolist()
    last = [lave.tokenizer.decode([t], clean_up_tokenization_spaces=True).strip() for t in toks]
    sc = [(float(r) - 1.0) / 2.0 if r in ("1", "2", "3") else 0.5 for r in last]
    assert len(last) == len(sc) == len(idx), (len(last), len(sc), len(idx))
    for k, v, r in zip(idx, sc, last):
        scores[k], raws[k] = float(v), r
    s += len(idx)
assert len(scores) == len(recs), (len(scores), len(recs))
judge = [{"item": recs[k]["item"], "score": scores[k], "raw": raws[k], "unexpected": raws[k] not in ("1", "2", "3")}
         for k in range(len(recs))]
json.dump(judge, open(f"{OUT}/k06_judge.json", "w"), indent=0)
n_bad = sum(j["unexpected"] for j in judge)
print(f"JUDGE_DONE {len(judge)} | unexpected outputs {n_bad} | mean score {np.mean([j['score'] for j in judge]):.3f}")
del lave; gc.collect(); torch.cuda.empty_cache()
"""),
          md("""
## 5. NLI (DeBERTa-v2-xlarge-mnli, primary with-question template) → the four Table-6 signals → rows
"""),
          code("""
from signals import NLIConfig
from nli import load_nli_model, score_pairs
cfg = NLIConfig()
nli_model, nli_tok, cls = load_nli_model(cfg, "cuda:0")
scorer = lambda pairs, U: score_pairs(pairs, U, nli_model, nli_tok, cfg, "cuda:0")
rows, t1 = [], time.perf_counter()
for k, r in enumerate(recs):
    sig = K.signals_for_item(r, scorer, cls["entailment"])
    rows.append({**sig, **K.labels(r["a0"], r["refs"], scores[k]), "a0": r["a0"]})
    if (k + 1) % 100 == 0:
        print(f"nli {k + 1}/{len(recs)}  {(time.perf_counter() - t1) / 60:.1f} min", flush=True)
with open(f"{OUT}/k06_rows.jsonl", "w") as fh:
    for row in rows:
        fh.write(json.dumps(row) + "\\n")
print("NLI_DONE", len(rows))
"""),
          md("## 6. Pre-declared analysis and verdict (`code/k06_vse_rep.py`)"),
          code("""
meta = {"qwen_mode": MODE, "answers_reused": REUSE, "items_generated": len(recs), "stopped_early": stopped_early,
        "generation_min": round(GEN_MIN, 1), "judge_unexpected": n_bad,
        "transformers": transformers.__version__, "torch": torch.__version__}
rep = K.analyze(rows, meta=meta, out_dir=OUT)
print(K.report_md(rep))
print("K06_ANALYZE_OK", rep["verdict"])
"""),
          md("## 7. Bundle"),
          code("""
import shutil
!sha256sum /kaggle/working/K06_outputs/*
shutil.make_archive("/kaggle/working/K06_outputs", "zip", OUT)
print(f"total runtime {(time.time() - T0) / 60:.1f} min (measured)")
print("K06_COMPLETE")
""")]
    if variant == "b":
        nb = to_variant_b(nb)
        OUT = OUT.with_name("K06b_VSE_replication_kaggle.ipynb")
    doc = {"cells": nb, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                     "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    OUT.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    size = OUT.stat().st_size
    print("wrote", OUT, f"{size / 1e6:.2f} MB", hashlib.sha256(OUT.read_bytes()).hexdigest())
    assert size < 1_000_000, "Kaggle limit: notebook source must be < 1 MB"
    for k, h in hashes.items():
        print(f"  {h}  {k}")


B_MSGS_OLD = '''def _msgs(image, question):                             # K06: the question only (no answer-format instruction)
    return [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": question}]}]'''
B_MSGS_NEW = '''_SHORT = ("Answer the question with a single short phrase (1-5 words). "
          "Do not explain. Do not write a sentence.")           # K06b: K01_r2's prompt, verbatim

def _msgs(image, question):
    return [{"role": "user", "content": [{"type": "image", "image": image},
                                         {"type": "text", "text": f"{_SHORT}\\nQuestion: {question}"}]}]'''
B_TRIM_OLD = '''texts = [" ".join(s.split()) for s in processor.batch_decode(gen, skip_special_tokens=True)]'''
B_TRIM_NEW = '''texts = [s.split("\\n")[0].strip() for s in processor.batch_decode(gen, skip_special_tokens=True)]  # K01 _trim'''


def to_variant_b(nb):
    """K06b = K06 with K01's short-answer prompt and 8 new tokens (asserted text substitutions)."""
    def subst(src, old, new):
        assert src.count(old) == 1, (old[:60], src.count(old))
        return src.replace(old, new)
    out = []
    for c in nb:
        src = "".join(c["source"])
        if "# K06 — paper-faithful VSE replication" in src:
            src = subst(src, "# K06 — paper-faithful VSE replication", "# K06b — paper-faithful VSE replication")
            src = src + "\n" + VARIANT_B
        if 'print("EMBED_OK' in src:
            src = subst(src, 'OUT = "/kaggle/working/K06_outputs"',
                        'K.MAX_NEW_TOKENS = 8                                    # K06b: K01 length (pre-declared 28 Oct)\n'
                        'OUT = "/kaggle/working/K06b_outputs"')
        if "def _msgs(image, question):" in src:
            src = subst(src, B_MSGS_OLD, B_MSGS_NEW)
            src = subst(src, B_TRIM_OLD, B_TRIM_NEW)
        src = src.replace("k06_answers.jsonl", "k06b_answers.jsonl").replace("K06_outputs", "K06b_outputs")
        out.append(dict(c, source=src.splitlines(keepends=True)))
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    build(*[x for x in args if x != "--b"], variant="b" if "--b" in args else "a")
