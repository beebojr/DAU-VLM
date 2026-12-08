"""Build the two decision-data notebooks (pre-declared: docs/DECISION_PILOT_PREDECLARATION.md, amendments 2, 3, 7).

  python notebooks/build_k07_k08_notebooks.py [LAVE_DIR] [K06B_OUTPUTS_DIR]

K07 (Qwen2.5-VL-7B, ~45 min est.): for K06b's 545 stored answers (embedded), adds what D02 needs and K06b did not store:
    s1 word confidence  = K01's generate_answer (greedy, output scores), re-run on the same prompt; its answer must match
                          the stored a0 (mismatches are counted and reported);
    s2 self-check P(yes) = K01's selfprompt_yes_prob, verbatim, on the stored a0;
    LAVE scores for every "try again" candidate (majority of the first 10 / first 5 clean samples).
K08 (Qwen2.5-VL-3B, ~3-4 h est.): the K06b notebook unchanged except the model id and output names, plus the same
    extras. Gives D03 (the decision procedure on a second model) and D04 (3B -> 7B escalation).

Both reuse K06b's cells as built by build_k06_vse_rep_notebook.py (asserted substitutions), so prompts, sampling, noise,
judge and NLI are identical to K06b.
"""
from __future__ import annotations

import base64
import hashlib
import json
import pathlib
import sys
import zlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "notebooks"))
import build_k06_vse_rep_notebook as K6  # noqa: E402

K06B_DEFAULT = ROOT / "notebooks" / "runs" / "K06b_run1"
MODEL_3B = "Qwen/Qwen2.5-VL-3B-Instruct"
md, code = K6.md, K6.code


def sha(b):
    return hashlib.sha256(b).hexdigest()


def k06b_cells(lave_dir):
    """K06b's cells, exactly as the K06 builder makes them (built in memory, nothing written)."""
    import contextlib
    import io
    import tempfile
    saved = K6.OUT
    with tempfile.TemporaryDirectory() as tmp:
        K6.OUT = pathlib.Path(tmp) / "K06_VSE_replication_kaggle.ipynb"
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                K6.build(lave_dir, variant="b")
            nb = json.loads((pathlib.Path(tmp) / "K06b_VSE_replication_kaggle.ipynb").read_text(encoding="utf-8"))
        finally:
            K6.OUT = saved
    return nb["cells"]


def src(c):
    return "".join(c["source"])


def with_src(c, s):
    return dict(c, source=s.splitlines(keepends=True))


def subst(s, old, new, count=1):
    assert s.count(old) == count, (old[:70], s.count(old))
    return s.replace(old, new)


def find(cells, marker):
    idx = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and marker in src(c)]
    assert len(idx) == 1, (marker, idx)
    return idx[0]


# ----------------------------------------------------------------------------- shared new cells
EXTRAS_MD = """
## Extras for the decision experiments: s1 word confidence and s2 self-check (K01 definitions)
`generate_answer` and `selfprompt_yes_prob` are K01_r2's functions, verbatim except one line: the decode wraps the 1-D
token tensor in a batch (`gen.unsqueeze(0)`), because transformers 5 decodes a bare 1-D tensor as one string. The prompt
is K06b's `_msgs`, which is K01's. s1 is re-generated greedily with the same prompt and token limit; the answer should
equal the stored a0 (mismatches are counted, never hidden). s2 is asked about the stored a0.
"""

EXTRAS = '''
import torch.nn.functional as F
if "model" not in globals():                          # K08 re-run with attached answers: generation was skipped
    model = load_qwen("fp16"); print("QWEN_OK fp16 (for extras)")
sys.path.insert(0, "/kaggle/working/code")
import decision_policy as DP
from signals import _vqa_norm

def _trim(s):                                          # K01_r2 helper, verbatim
    return s.split("\\n")[0].strip()

def build_inputs(image, question):                     # K01_r2 helper, verbatim (K06b's _msgs is K01's)
    m = _msgs(image, question)
    text = processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
    ii, vi = process_vision_info(m)
    return processor(text=[text], images=ii, videos=vi, padding=True, return_tensors="pt").to(model.device)

@torch.no_grad()
def generate_answer(inputs, max_new_tokens=24):        # K01_r2, verbatim except the decode line
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                         output_scores=True, return_dict_in_generate=True)
    gen = out.sequences[0, inputs["input_ids"].shape[1]:]
    logps, ents = [], []
    for s, tok in zip(out.scores, gen):
        lp = F.log_softmax(s, dim=-1)[0]
        logps.append(lp[tok].item()); ents.append(-(lp.exp() * lp).sum().item())
    ans = _trim(processor.batch_decode(gen.unsqueeze(0), skip_special_tokens=True)[0])
    return ans, sum(logps)/max(len(logps),1), (min(logps) if logps else 0.0), (sum(ents)/max(len(ents),1))

@torch.no_grad()
def selfprompt_yes_prob(image, question, answer):      # K01_r2, verbatim
    prompt = (f"Question: {question}\\nAnswer: {answer}\\nIs the given answer correct? Answer yes or no:")
    m = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
    ii, vi = process_vision_info(m)
    inp = processor(text=[text], images=ii, videos=vi, padding=True, return_tensors="pt").to(model.device)
    logits = model(**inp).logits[0, -1]
    probs = F.softmax(logits, dim=-1)
    tok = processor.tokenizer
    def ids(ws): return {tok.convert_tokens_to_ids(w) for w in ws if tok.convert_tokens_to_ids(w) != tok.unk_token_id}
    yes_ids, no_ids = ids(["yes"," yes","Yes"," Yes"]), ids(["no"," no","No"," No"])
    yes_ids.discard(None); no_ids.discard(None)
    assert yes_ids and no_ids, "yes/no not single tokens — STOP"
    py = sum(probs[i].item() for i in yes_ids); pn = sum(probs[i].item() for i in no_ids)
    yes_logit = max(logits[i].item() for i in yes_ids); no_logit = max(logits[i].item() for i in no_ids)
    return py/(py+pn+1e-12), yes_logit, no_logit

XF = f"{OUT}/decision_extras.jsonl"
_prevx = sorted(glob.glob("/kaggle/input/**/decision_extras.jsonl", recursive=True))
if _prevx and not os.path.exists(XF):                  # resume the extras too (K08 only; see the RESUME note above)
    _okx = []
    for _l in open(_prevx[0]):
        try: _okx.append(json.loads(_l))
        except Exception: pass
    with open(XF, "w") as _fh:
        for _r in _okx: _fh.write(json.dumps(_r) + "\\n")
    print("RESUMED extras", len(_okx), "items from", _prevx[0])
xdone = {json.loads(l)["item"] for l in open(XF)} if os.path.exists(XF) else set()
t1 = time.perf_counter()
for n, r in enumerate(recs, start=1):
    if r["item"] in xdone:
        continue
    ex = ds[r["item"]]
    assert ex["question"] == r["question"], ("dataset order differs", r["item"])
    a, mlp, mnlp, ent = generate_answer(build_inputs(ex["image"], r["question"]), max_new_tokens=K.MAX_NEW_TOKENS)
    py, yl, nl = selfprompt_yes_prob(ex["image"], r["question"], r["a0"])
    row = {"item": r["item"], "a0": r["a0"], "regen_a0": a, "regen_match": a == r["a0"], "mean_logp": mlp,
           "min_logp": mnlp, "tok_entropy": ent, "p_yes": py, "yes_logit": yl, "no_logit": nl}
    with open(XF, "a") as fh:
        fh.write(json.dumps(row) + "\\n")
    if n % 100 == 0:
        print(f"extras {n}/{len(recs)}  {(time.perf_counter() - t1) / 60:.1f} min", flush=True)
xrows = [json.loads(l) for l in open(XF)]
assert sorted(x["item"] for x in xrows) == sorted(r["item"] for r in recs)
n_mis = sum(not x["regen_match"] for x in xrows)
print(f"EXTRAS_DONE {len(xrows)} | regenerated a0 differs from stored a0: {n_mis} | mean p_yes "
      f"{np.mean([x['p_yes'] for x in xrows]):.3f} | mean logp {np.mean([x['mean_logp'] for x in xrows]):.3f}")
for x in [x for x in xrows if not x["regen_match"]][:5]:
    print("   mismatch:", x["item"], repr(x["a0"]), "vs", repr(x["regen_a0"]))
del model; gc.collect(); torch.cuda.empty_cache()
'''

JUDGE_MD = """
## LAVE scores for the "try again" candidates (official code, Flan-T5-XL, the same parsing as the a0 judge)
A candidate is the majority answer of the first 10 (and, for a secondary analysis, the first 5) clean samples, chosen by
`decision_policy.majority` (VQA normalisation; empty answers never win; ties go to the earliest). Consistency check: a
candidate whose text equals a0 must get a0's score.
"""

JUDGE = '''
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

def judge_entries(lave, entries):
    """entries: list of (answer, refs, question). Same batching, OOM halving and parsing as the a0 judge cell."""
    scores, raws, b, s = {}, {}, 8, 0
    order = sorted(range(len(entries)), key=lambda k: len(entries[k][0]))
    while s < len(order):
        idx = order[s:s + b]
        try:
            ids = lave.generate([lave.build_prompt(entries[k][0], entries[k][1], entries[k][2]) for k in idx])
        except Exception as e:  # noqa: BLE001
            if ("out of memory" not in str(e).lower() and type(e).__name__ != "OutOfMemoryError") or b == 1:
                raise
            b = max(1, b // 2); torch.cuda.empty_cache(); print("OOM -> batch", b); continue
        pos = (ids == lave.tokenizer.eos_token_id).float().argmax(dim=1) - 1
        toks = ids[torch.arange(ids.size(0), device=ids.device), pos].tolist()
        last = [lave.tokenizer.decode([t], clean_up_tokenization_spaces=True).strip() for t in toks]
        sc = [(float(r) - 1.0) / 2.0 if r in ("1", "2", "3") else 0.5 for r in last]
        assert len(last) == len(sc) == len(idx)
        for k, v, r in zip(idx, sc, last):
            scores[k], raws[k] = float(v), r
        s += len(idx)
    assert len(scores) == len(entries)
    return [scores[k] for k in range(len(entries))], [raws[k] for k in range(len(entries))]

cand, seen = [], set()
for r in recs:
    for m, k in ((10, 5), (5, 3)):
        rep, _, _ = DP.majority(r["clean_sampled"], _vqa_norm, m=m, min_agree=k)
        if rep and (r["item"], rep) not in seen:
            seen.add((r["item"], rep)); cand.append((r["item"], rep, r["refs"], r["question"]))
lave = LaveFT5Local()
sc, raw = judge_entries(lave, [(a, refs, q) for _, a, refs, q in cand])
rj = [{"item": i, "answer": a, "score": s, "raw": w, "unexpected": w not in ("1", "2", "3")}
      for (i, a, _, _), s, w in zip(cand, sc, raw)]
json.dump(rj, open(f"{OUT}/retry_judge.json", "w"), indent=0)
a0score = {j["item"]: j["score"] for j in json.load(open(A0_JUDGE))}
a0text = {r["item"]: r["a0"] for r in recs}
same = [x for x in rj if x["answer"] == a0text[x["item"]]]
agree = sum(x["score"] == a0score[x["item"]] for x in same)
print(f"RETRY_JUDGE_DONE {len(rj)} candidates | unexpected {sum(x['unexpected'] for x in rj)} | "
      f"candidates equal to a0: {len(same)}, same score as a0's judge: {agree}")
assert agree >= 0.98 * len(same), "the judge gives a different score to the same answer: STOP and report"
del lave; gc.collect(); torch.cuda.empty_cache()
'''


def embed_cell(files, out_name, extra_lines=""):
    blobs = {k: p.read_bytes() for k, p in files.items()}
    hashes = {k: sha(b) for k, b in blobs.items()}
    payload = {k: base64.b64encode(zlib.compress(b, 9)).decode() for k, b in blobs.items()}
    return code(f"""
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
K.MAX_NEW_TOKENS = 8                                    # K06b's length
OUT = "/kaggle/working/{out_name}"; os.makedirs(OUT, exist_ok=True)
{extra_lines}
print("EMBED_OK | items", K.ITEMS[0], "-", K.ITEMS[-1], "| M", K.M, "| T", K.TEMP, "| sigma", K.SIGMA,
      "| max tokens", K.MAX_NEW_TOKENS)
"""), hashes


def code_files(lave_dir):
    f = {f"code/{n}": ROOT / "code" / n for n in ("signals.py", "vse.py", "nli.py", "k06_vse_rep.py", "decision_policy.py")}
    f.update({f"lave/{n}": pathlib.Path(lave_dir) / n for n in ("lave.py", "lave_ft5.py", "data/lave_demos.json",
                                                                "data/lave_demos_binary.json")})
    return f


def bundle(out_name, marker):
    return code(f"""
import shutil
!sha256sum /kaggle/working/{out_name}/*
shutil.make_archive("/kaggle/working/{out_name}", "zip", "/kaggle/working/{out_name}")
print(f"total runtime {{(time.time() - T0) / 60:.1f}} min (measured)")
print("{marker}")
""")


def write(nb_cells, path):
    doc = {"cells": nb_cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                          "name": "python3"}, "language_info": {"name": "python"}},
           "nbformat": 4, "nbformat_minor": 5}
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    size = path.stat().st_size
    assert size < 1_000_000, f"Kaggle limit: {path.name} is {size} bytes"
    print("wrote", path, f"{size / 1e6:.2f} MB", sha(path.read_bytes()))


# ----------------------------------------------------------------------------- K07
def build_k07(lave_dir, k06b_dir):
    base = k06b_cells(lave_dir)
    env = base[find(base, "nvidia-smi")]
    load = src(base[find(base, "MODEL_ID = ")])
    start, end = load.index("# Run 2 (28 Oct)"), load.index("processor = AutoProcessor")
    load = load[:start] + "REUSE = False                                          # K07 always loads the model\n" + load[end:]
    load = subst(load, 'MODE = "fp16 (reused run 1 answers)" if REUSE else "fp16"', 'MODE = "fp16"')
    files = code_files(lave_dir)
    k06b_dir = pathlib.Path(k06b_dir)
    files["k06b/k06b_answers.jsonl"] = k06b_dir / "k06b_answers.jsonl"
    files["k06b/k06_judge.json"] = k06b_dir / "k06_judge.json"
    ans_sha = sha(files["k06b/k06b_answers.jsonl"].read_bytes())
    emb, hashes = embed_cell(files, "K07_outputs",
                             'recs = [json.loads(l) for l in open("/kaggle/working/k06b/k06b_answers.jsonl")]\n'
                             'A0_JUDGE = "/kaggle/working/k06b/k06_judge.json"\n'
                             'assert [r["item"] for r in recs] == list(K.ITEMS), "embedded K06b answers incomplete"\n'
                             'print("K06b answers:", len(recs), "items")')
    cells = [md(f"""
# K07 — decision data for the 7B model (items 600–1144, K06b's answers)

**Why.** The decision experiment D02 (answer / try again / abstain, `docs/DECISION_PILOT_PREDECLARATION.md`) needs two
signals K06b did not store, s1 word confidence and s2 self-check, and LAVE scores for the "try again" answers. This
notebook computes exactly those for K06b's 545 stored answers (embedded, sha256 `{ans_sha[:16]}…`). Nothing is
generated anew except the greedy re-run that gives s1's log-probabilities.

**Run settings.** Accelerator **GPU T4 x2**, **Internet on**, **Add Input → dataset `beebojr/aokvqa-val`**. No token.
**Save Version → Save & Run All (Commit)**. Expected ≈ 45–60 min *(est.)*.

**Markers:** `EMBED_OK`, `QWEN_OK fp16`, `extras …/545`, `EXTRAS_DONE`, `RETRY_JUDGE_DONE`, `K07_COMPLETE`.
Send back `K07_outputs.zip` (or `decision_extras.jsonl` + `retry_judge.json`).

Built by `notebooks/build_k07_k08_notebooks.py`.
"""), env, md("## 0. Embedded code and K06b's answers (zlib + sha256-verified)"), emb,
             md("## 1. Qwen2.5-VL-7B-Instruct in fp16 over both GPUs (K06b's cell), + A-OKVQA val"), with_src(base[find(base, "MODEL_ID = ")], load),
             md(EXTRAS_MD), code(EXTRAS), md(JUDGE_MD), code(JUDGE), md("## Bundle"), bundle("K07_outputs", "K07_COMPLETE")]
    return cells, hashes


# ----------------------------------------------------------------------------- K08

# ----------------------------------------------------------------------------- K08 numerics (28 Oct, after run 1 failed)
GUARD = """from transformers import LogitsProcessor, LogitsProcessorList

class FiniteGuard(LogitsProcessor):
    \"\"\"K08: raise a normal Python error on NaN / +inf logits. Run 1 died with a CUDA device-side assert in sampling
    (invalid probabilities); that kills the CUDA context. The guard fires first, so the item can be redone in fp32.
    It also stops greedy decoding from silently turning NaN logits into token 0 ('!').\"\"\"
    def __call__(self, input_ids, scores):
        if bool(torch.isnan(scores).any() | torch.isposinf(scores).any() | torch.isneginf(scores).all(dim=-1).any()):
            raise FloatingPointError("non-finite logits")
        return scores

"""

FP32_MD = """
## Numerics guard (added 28 Oct after K08 run 1 failed on one item)
Run 1 generated 400 items, then died with `CUDA error: device-side assert triggered` while sampling on the noisy views
(the usual cause is NaN/inf probabilities from fp16 overflow). `FiniteGuard` turns that into a Python error before
sampling; the item is then redone **entirely in fp32** (same seeds, same views), after which the fp16 model is reloaded.
Items done in fp32 are flagged in the answers file (`fp32: true`) and counted in the markers. On resume, any earlier
answer that is empty or made only of `!` (what greedy decoding yields from NaN logits) is dropped and regenerated.
"""

FP32_CELL = """
import contextlib, math

@contextlib.contextmanager
def fp32_mode():
    \"\"\"Free the fp16 model, load the same weights in fp32, rebind the global `model`, and restore fp16 afterwards.\"\"\"
    global model
    model = None; gc.collect(); torch.cuda.empty_cache()
    model = load_qwen("fp32")
    print("FP32_MODEL_LOADED", flush=True)
    try:
        yield
    finally:
        model = None; gc.collect(); torch.cuda.empty_cache()
        model = load_qwen("fp16")
        print("FP16_MODEL_RESTORED", flush=True)
"""

SUSPECT = """
def _bad_text(t):
    t = str(t).strip()
    return (not t) or set(t) <= {"!"}

def _suspect(r):
    return _bad_text(r["a0"]) or any(_bad_text(t) for t in list(r["clean_sampled"]) + list(r["noisy_sampled"]))

if os.path.exists(CKPT):
    _raw = open(CKPT).read().splitlines()
    _all = []
    for _l in _raw:
        try: _all.append(json.loads(_l))
        except Exception: pass                                   # a line cut off by a crash is dropped
    _keep = [r for r in _all if not _suspect(r)]
    if len(_keep) != len(_raw):
        with open(CKPT, "w") as _fh:
            for _r in _keep: _fh.write(json.dumps(_r) + "\\n")
        print("DROPPED_SUSPECT", len(_raw) - len(_keep), "of", len(_raw), "saved items (cut-off line, empty or '!'-only answers); they are regenerated")
"""

GEN_OLD = """    torch.manual_seed(K.SEED + i)
    a0, t_a0 = generate([img], q, sample=False)
    clean, t_clean = generate([img] * K.M, q, sample=True)
    rng = np.random.default_rng([K.SEED, i])
    views = [perturb(img, K.SIGMA, rng) for _ in range(K.M)]
    noisy, t_noisy = generate(views, q, sample=True)
"""
GEN_NEW = """    def _gen_item():
        torch.manual_seed(K.SEED + i)
        a0, t_a0 = generate([img], q, sample=False)
        clean, t_clean = generate([img] * K.M, q, sample=True)
        rng = np.random.default_rng([K.SEED, i])
        views = [perturb(img, K.SIGMA, rng) for _ in range(K.M)]
        noisy, t_noisy = generate(views, q, sample=True)
        return a0, t_a0, clean, t_clean, noisy, t_noisy
    used32, failed = False, None
    if i in FORCE_FP32:
        failed = "crashed the fp16 run twice (runs 1 and 2)"
    else:
        try:
            a0, t_a0, clean, t_clean, noisy, t_noisy = _gen_item()
        except FloatingPointError as e:
            failed = str(e)
    if failed is not None:                                   # handled outside the except block so its tensors are freed
        print(f"NONFINITE item {i}: {failed} -> redoing this item in fp32", flush=True)
        with fp32_mode():
            a0, t_a0, clean, t_clean, noisy, t_noisy = _gen_item()
        used32 = True
"""
GEN_REC_OLD = '"trunc": {"a0": t_a0[0], "clean": sum(t_clean), "noisy": sum(t_noisy)}}'
GEN_REC_NEW = '"trunc": {"a0": t_a0[0], "clean": sum(t_clean), "noisy": sum(t_noisy)}, "fp32": used32}'
GEN_CHECK = """
_n32 = sum(bool(r.get("fp32")) for r in recs); _nbad = sum(_suspect(r) for r in recs)
print(f"NUMERIC_CHECK fp32 items {_n32} {[r['item'] for r in recs if r.get('fp32')]} | empty or '!'-only answers {_nbad}")
assert _nbad == 0, "suspect answers remain: STOP and report"
"""

EXT_OLD = """    a, mlp, mnlp, ent = generate_answer(build_inputs(ex["image"], r["question"]), max_new_tokens=K.MAX_NEW_TOKENS)
    py, yl, nl = selfprompt_yes_prob(ex["image"], r["question"], r["a0"])
"""
EXT_NEW = """    def _extras_for():
        a_, mlp_, mnlp_, ent_ = generate_answer(build_inputs(ex["image"], r["question"]), max_new_tokens=K.MAX_NEW_TOKENS)
        py_, yl_, nl_ = selfprompt_yes_prob(ex["image"], r["question"], r["a0"])
        return a_, mlp_, mnlp_, ent_, py_, yl_, nl_
    used32 = False
    v = _extras_for()
    if not all(math.isfinite(float(x)) for x in v[1:]):          # NaN/inf log-probabilities in fp16: redo in fp32
        print(f"NONFINITE extras item {r['item']} -> redoing in fp32", flush=True)
        with fp32_mode():
            v = _extras_for()
        assert all(math.isfinite(float(x)) for x in v[1:]), "non-finite extras even in fp32: STOP and report"
        used32 = True
    a, mlp, mnlp, ent, py, yl, nl = v
"""


import base64 as _b64, zlib as _zl
_P8 = pathlib.Path(__file__).resolve().parent / "runs" / "K08_run2_partial" / "k08_answers.jsonl"
if _P8.exists():
    _blob = _b64.b64encode(_zl.compress(_P8.read_bytes(), 9)).decode()
    PARTIAL_EMBED = ("# Runs 1 and 2 both crashed at item 1013 (CUDA device-side assert, fp16). Run 2's 413 saved answers (items\n"
                     "# 600-1012, none suspect) are embedded here so no input is needed; item 1013 is done straight in fp32.\n"
                     f"_EMB8_SHA = '{hashlib.sha256(_P8.read_bytes()).hexdigest()}'\n"
                     "import base64 as _b64, zlib as _zl, hashlib as _hl\n"
                     f"_emb8 = _zl.decompress(_b64.b64decode('{_blob}'))\n"
                     "assert _hl.sha256(_emb8).hexdigest() == _EMB8_SHA\n"
                     "os.makedirs('/kaggle/working/k08_prev', exist_ok=True)\n"
                     "open('/kaggle/working/k08_prev/k08_answers.jsonl', 'wb').write(_emb8)\n"
                     "_EMB8 = ['/kaggle/working/k08_prev/k08_answers.jsonl']\n"
                     "FORCE_FP32 = {1013}\n")
else:
    PARTIAL_EMBED = "_EMB8 = []\nFORCE_FP32 = set()\n"


def build_k08(lave_dir):
    base = k06b_cells(lave_dir)
    files = code_files(lave_dir)
    emb, hashes = embed_cell(files, "K08_outputs")
    out = []
    for c in base:
        s = src(c)
        if s.startswith("# K06b — paper-faithful VSE replication"):
            c = md("""
# K08 — the K06b run with Qwen2.5-VL-3B-Instruct, plus the decision extras (items 600–1144)

**Why.** Two pre-declared decision experiments (`docs/DECISION_PILOT_PREDECLARATION.md`, amendments 3 and 7) need a
second model: D03 repeats the answer / try again / abstain procedure on the 3B model, and D04 lets the 3B model hand
its unsure questions to the 7B model (K06b). Everything is K06b's notebook (same prompt, 8 tokens, M = 10, T = 1.0,
σ = 20, LAVE judge, NLI signals) with only the model id changed, plus K07's extras (s1, s2, LAVE for "try again").
The VSE numbers this run prints are descriptive for the 3B model; they are not a replication test.

**Run settings.** Accelerator **GPU T4 x2**, **Internet on**, **Add Input → dataset `beebojr/aokvqa-val`**. No token.
**Save Version → Save & Run All (Commit)**. Expected ≈ 3–4 h *(est.)*.

**Markers:** `EMBED_OK`, `QWEN_OK fp16`, `SMOKE_OK`, `ckpt …/545`, `GEN_DONE`, `EXTRAS_DONE`, `JUDGE_DONE`,
`RETRY_JUDGE_DONE`, `NLI_DONE`, `K06_ANALYZE_OK …`, `K08_COMPLETE`. Send back `K08_outputs.zip`.

Built by `notebooks/build_k07_k08_notebooks.py` from K06b's cells.
""")
        elif 'print("EMBED_OK' in s:
            c = emb
        elif "MODEL_ID = " in s:
            s = subst(s, 'MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"', GUARD + f'MODEL_ID = "{MODEL_3B}"')
            s = subst(s, '    if mode == "fp16":\n', '    if mode == "fp32":\n        return Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=torch.float32, **kw).eval()\n    if mode == "fp16":\n')
            s = subst(s, "out = model.generate(**inp, max_new_tokens=K.MAX_NEW_TOKENS, **kw)",
                      "out = model.generate(**inp, max_new_tokens=K.MAX_NEW_TOKENS, logits_processor=LogitsProcessorList([FiniteGuard()]), **kw)")
            s = s.replace("k06b_answers.jsonl", "k08_answers.jsonl")
            out.append(with_src(c, s))
            out.append(md(FP32_MD)); out.append(code(FP32_CELL))
            continue
        elif "GEN_DONE" in s:
            s = subst(s, "\nif not REUSE:\n    del model; gc.collect(); torch.cuda.empty_cache()", "")
            s = s.replace("k06b_answers.jsonl", "k08_answers.jsonl")
            assert s.count('CKPT = f"{OUT}/k08_answers.jsonl"') == 1
            s = s.replace('CKPT = f"{OUT}/k08_answers.jsonl"', 'CKPT = f"{OUT}/k08_answers.jsonl"\n'
                          '# RESUME (added 28 Oct, before the first K08 run): continue from a partial run attached as input.\n'
                          + PARTIAL_EMBED +
                          '_prev8 = sorted(glob.glob("/kaggle/input/**/k08_answers.jsonl", recursive=True)) + _EMB8\n'
                          '_prev8 = sorted(_prev8, key=lambda f: -sum(1 for _ in open(f)))   # the fullest partial wins\n'
                          'if _prev8 and not os.path.exists(CKPT):\n'
                          '    _ok = []\n'
                          '    for _l in open(_prev8[0]):\n'
                          '        try: _ok.append(json.loads(_l))\n'
                          '        except Exception: pass          # a line cut off by a crash is dropped\n'
                          '    with open(CKPT, "w") as _fh:\n'
                          '        for _r in _ok: _fh.write(json.dumps(_r) + "\\n")\n'
                          '    print("RESUMED", len(_ok), "items from", _prev8[0])\n' + SUSPECT)
            s = subst(s, GEN_OLD, GEN_NEW)
            s = subst(s, GEN_REC_OLD, GEN_REC_NEW)
            s = subst(s, "GEN_MIN = (time.time() - T0) / 60", GEN_CHECK + "GEN_MIN = (time.time() - T0) / 60")
            c = with_src(c, s)
        elif "JUDGE_DONE" in s and "LaveFT5Local" in s:
            ex8 = EXTRAS.replace("import torch.nn.functional as F", "import torch.nn.functional as F, math", 1)
            ex8 = subst(ex8, EXT_OLD, EXT_NEW)
            ex8 = subst(ex8, '"yes_logit": yl, "no_logit": nl}', '"yes_logit": yl, "no_logit": nl, "fp32": used32}')
            ex8 = subst(ex8, 'n_mis = sum(not x["regen_match"] for x in xrows)',
                        'n_mis = sum(not x["regen_match"] for x in xrows)\nprint("EXTRAS_FP32", sum(bool(x.get("fp32")) for x in xrows), "items redone in fp32")')
            out.append(md(EXTRAS_MD)); out.append(code(ex8))
            c = with_src(c, s.replace("K06b_outputs", "K08_outputs"))
            out.append(c)
            out.append(md(JUDGE_MD)); out.append(code('A0_JUDGE = f"{OUT}/k06_judge.json"\n' + JUDGE))
            continue
        elif "K06_COMPLETE" in s:
            c = bundle("K08_outputs", "K08_COMPLETE")
        else:
            s2 = s.replace("K06b_outputs", "K08_outputs").replace("k06b_answers.jsonl", "k08_answers.jsonl")
            c = with_src(c, s2) if c["cell_type"] == "code" else c
        out.append(c)
    joined = "\n".join(src(c) for c in out if c["cell_type"] == "code")
    assert MODEL_3B in joined and "Qwen2.5-VL-7B-Instruct\"" not in joined
    assert joined.count("EXTRAS_DONE") == 1 and joined.count("RETRY_JUDGE_DONE") == 1
    assert "K06b_outputs" not in joined and "k06b_answers" not in joined
    # the extras must come after generation and before the model is deleted
    order = [find(out, "GEN_DONE"), find(out, "EXTRAS_DONE"), find(out, "RETRY_JUDGE_DONE"), find(out, "NLI_DONE")]
    assert order == sorted(order), order
    return out, hashes


if __name__ == "__main__":
    args = sys.argv[1:]
    lave = pathlib.Path(args[0]) if args else K6.LAVE_DEFAULT
    k06b = pathlib.Path(args[1]) if len(args) > 1 else K06B_DEFAULT
    c7, h7 = build_k07(lave, k06b); write(c7, ROOT / "notebooks" / "K07_decision_data_7B_kaggle.ipynb")
    c8, h8 = build_k08(lave); write(c8, ROOT / "notebooks" / "K08_decision_data_3B_kaggle.ipynb")
    for k, h in {**h7, **h8}.items():
        print(f"  {h}  {k}")
