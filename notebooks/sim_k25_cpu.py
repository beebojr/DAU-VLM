# K25 Qwen notebooks: sim_k22_cpu.py adapted (K22 -> K25, fresh3 -> fresh4, draw positions 1635-2179).
"""CPU simulation of the two K22 notebooks (harness copied from sim_k21_cpu.py): every code cell runs with stub Qwen /
processor / datasets / LAVE.

Checks the plumbing only, not the model: embeds and hashes, the question check against the dataset, the new draw
(545 + 545, disjoint from each other and from K12), seeds (20261127 + job index), sampling (5 return sequences, and the
pre-declared batch fallback), candidates (first answer always candidate 0, de-duplication), the teacher-forced pass
per candidate (3 layers, image mean only for the first answer), TEST-only grey and answerability passes, an injected
generation failure and an injected sampling failure, shard writing (complete jobs per shard), the judge (only
candidates without a stored mark), the time guard (PARTIAL), and resuming from a partial output attached as input
(same samples for the same job, nothing redone, judge resumed).
Usage: python notebooks/sim_k21_cpu.py
"""
import importlib.machinery
import io
import json
import re
import shutil
import subprocess
import sys
import time as _time
import types
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import build_k21_notebooks as B21  # noqa: E402

H, NL, V, IMG_ID, EOS = 16, 28, 300, 99, 2
VOCAB = {"yes": 10, " yes": 11, "Yes": 12, " Yes": 13, "no": 20, " no": 21, "No": 22, " No": 23}
STATE = {"fwd": 0, "gen": 0, "greedy": 0, "fail_gen_at": -1, "fail_sample_at": -1, "nrs_raises": False, "judged": 0}


class Batch(dict):
    def to(self, *_a, **_k):
        return self


def _text_ids(t):
    return [200 + (ord(c) % 90) for c in t]


class Tok:
    unk_token_id, pad_token_id, eos_token_id = 0, 1, EOS

    def convert_tokens_to_ids(self, w):
        return VOCAB.get(w, 0)


class Proc:
    tokenizer = Tok()

    def apply_chat_template(self, m, tokenize=False, add_generation_prompt=True):
        return "<sys>" + m[0]["content"][1]["text"] + "<asst>"

    def __call__(self, text, images, videos, return_tensors, padding=None):
        assert len(images) == len(text), (len(images), len(text))
        im = images[0]; k = max(1, (im.size[0] * im.size[1]) // 400)
        ids = [5, 6] + [IMG_ID] * k + _text_ids(text[0])
        assert all(t == text[0] for t in text)
        return Batch(input_ids=torch.tensor([ids] * len(text)), pix=torch.tensor(np.asarray(im).mean()))

    def batch_decode(self, gen, skip_special_tokens=True):
        return ["".join(chr(97 + (t % 26)) for t in row.tolist() if t >= 200) + "\nmore" for row in gen]


class Cfg:
    image_token_id, hidden_size, num_hidden_layers = IMG_ID, H, NL


class Out:
    def __init__(self, logits, hs=None):
        self.logits, self.hidden_states = logits, hs


class FakeQwen:
    device = "cpu"; config = Cfg()
    generation_config = type("GC", (), {"eos_token_id": [EOS], "do_sample": True, "repetition_penalty": 1.05,
                                        "top_k": 1, "top_p": 0.001, "temperature": 0.1})()

    def eval(self):
        return self

    def parameters(self):
        return iter([torch.zeros(1)])

    def __call__(self, input_ids, pix=None, output_hidden_states=False, **_):
        STATE["fwd"] += 1
        L = input_ids.shape[1]
        g = torch.Generator().manual_seed(int(input_ids.sum()) % 10_000)
        lg = torch.randn(1, L, V, generator=g)
        hs = tuple(torch.randn(1, L, H, generator=g) + float(pix or 0) / 255 for _ in range(NL + 1)) if output_hidden_states else None
        return Out(lg, hs)

    def generate(self, input_ids, max_new_tokens, do_sample, logits_processor, pix=None, num_return_sequences=1,
                 temperature=None, top_k=None, top_p=None, **_):
        STATE["gen"] += 1
        if STATE["gen"] == STATE["fail_gen_at"]:
            raise FloatingPointError("non-finite logits")
        if not do_sample:
            STATE["greedy"] += 1
            assert input_ids.shape[0] == 1 and num_return_sequences == 1
            new = torch.tensor([[200 + (int(input_ids.sum()) % 7), 201, EOS]])
            return torch.cat([input_ids, new], 1)
        assert temperature == 1.0 and top_k == 0 and top_p == 1.0, (temperature, top_k, top_p)
        if STATE["gen"] == STATE["fail_sample_at"]:
            raise FloatingPointError("non-finite logits")
        if num_return_sequences > 1:
            if STATE["nrs_raises"]:
                raise RuntimeError("simulated: num_return_sequences not supported for this model")
            assert input_ids.shape[0] == 1
            n = num_return_sequences
        else:
            n = input_ids.shape[0]
        assert n == 5, n
        new = torch.randint(200, 204, (n, 2))                    # global RNG: reproducible through torch.manual_seed
        new[torch.rand(n) < 0.05] = EOS                          # an occasional empty sample
        return torch.cat([input_ids[:1].repeat(n, 1), new, torch.full((n, 1), EOS)], 1)


# ------------------------------------------------------------------ fake libraries
fake_tf = types.ModuleType("transformers"); fake_tf.__version__ = "sim"
fake_tf.Qwen2_5_VLForConditionalGeneration = type("Q", (), {"from_pretrained": staticmethod(lambda *a, **k: FakeQwen())})
fake_tf.AutoProcessor = type("P", (), {"from_pretrained": staticmethod(lambda *a, **k: Proc())})
fake_tf.LogitsProcessor = object
fake_tf.LogitsProcessorList = list


class _T5:
    def to(self, *_):
        return self

    def eval(self):
        return self


fake_tf.AutoTokenizer = type("AT", (), {"from_pretrained": staticmethod(lambda *a, **k: Tok())})
fake_tf.T5ForConditionalGeneration = type("T5", (), {"from_pretrained": staticmethod(lambda *a, **k: _T5())})
qvu = types.ModuleType("qwen_vl_utils"); qvu.process_vision_info = lambda m: ([m[0]["content"][0]["image"]], None)
lave = types.ModuleType("lave")


class LaveBase:
    def __init__(self, demos_file, binary_demos_file):
        assert Path(demos_file).exists() and Path(binary_demos_file).exists()


lave.LaveBase = LaveBase
lave_ft5 = types.ModuleType("lave_ft5")


class LaveFT5(LaveBase):
    def build_prompt(self, a, refs, q):
        assert isinstance(refs, list) and refs and a and q
        return f"{q}|{a}"

    def generate(self, prompts):
        STATE["judged"] += len(prompts)
        return torch.tensor([[0, 7, EOS] for _ in prompts])


lave_ft5.LaveFT5 = LaveFT5
Tok.decode = lambda self, t, clean_up_tokenization_spaces=True: "3"

GIVEN = {p: B21.given_jobs(p) for p in ("train_k20set", "test")}
QV = {}
for p, J in GIVEN.items():
    for j in J:
        QV[("val" if j["split"] in ("partA", "partB") else "train", j["item"])] = j["question"]
RNG = np.random.default_rng(3)
N_TRAIN, N_VAL = 17056, 1145


class FakeDS:
    def __init__(self, split):
        self.split = split

    def __len__(self):
        return N_VAL if self.split == "val" else N_TRAIN

    def __getitem__(self, k):
        i = int(k); w, h = 30 + i % 7, 20 + i % 5
        im = Image.fromarray(RNG.integers(0, 255, size=(h, w, 3), dtype=np.uint8))
        return {"image": im, "question": QV.get((self.split, i), f"q {i}?"), "direct_answers": "['red', 'red', 'blue']"}


def load_dataset(name, split):
    assert name == "HuggingFaceM4/A-OKVQA"
    return FakeDS("val" if split == "validation" else "train")


fake_ds = types.ModuleType("datasets"); fake_ds.load_dataset = load_dataset
for name, m in (("transformers", fake_tf), ("qwen_vl_utils", qvu), ("datasets", fake_ds), ("lave", lave), ("lave_ft5", lave_ft5)):
    m.__spec__ = importlib.machinery.ModuleSpec(name, None); sys.modules[name] = m
subprocess.run = lambda *a, **k: None
torch.cuda.device_count = lambda: 2
torch.cuda.empty_cache = lambda: None

CLOCK = {"step": 0.0, "off": 0.0}
_real_time = _time.time


def fake_time():                                               # advances CLOCK["step"] seconds per call (time guard test)
    CLOCK["off"] += CLOCK["step"]
    return _real_time() + CLOCK["off"]


_time.time = fake_time


def run(part, tag):
    nb = HERE / B21.PARTS[part]
    cells = [c for c in json.loads(nb.read_text())["cells"] if c["cell_type"] == "code"]
    g = {"__name__": "__main__"}; buf = io.StringIO()
    with redirect_stdout(buf):
        for n, c in enumerate(cells):
            s = "\n".join(("pass  # " + l) if l.lstrip().startswith("!") else l for l in "".join(c["source"]).splitlines())
            exec(compile(s, f"{tag}-cell{n}", "exec"), g)
    return g, buf.getvalue()


def fresh_dirs():
    shutil.rmtree("/kaggle", ignore_errors=True); Path("/kaggle/working").mkdir(parents=True)


def load_out(part):
    out = Path(f"/kaggle/working/K21_{part}_outputs")
    jm = [json.loads(l) for l in open(out / "jobs.jsonl")]
    cm = [json.loads(l) for l in open(out / "cands.jsonl")]
    jd = [json.loads(l) for l in open(out / "judge.jsonl")]
    return out, jm, cm, jd


def check_full(part, g, log):
    out, jm, cm, jd = load_out(part)
    JOBS = g["JOBS"]; key = g["key"]
    n_exp = {"train_k20set": 4087, "train_new": 545 * 7, "test": 273 * 7 + 545 * 7}[part]
    assert len(JOBS) == n_exp and len(jm) == n_exp and len({r["key"] for r in jm}) == n_exp, (len(JOBS), len(jm))
    # draw
    ir = json.load(open(out / "items_refs.json")); k12 = set(B21.k12_items())
    dn, df = set(ir["draw"]["new"]), set(ir["draw"]["fresh2"])
    assert len(dn) == len(df) == 545 and not (dn & df) and not ((dn | df) & k12) and ir["train_len"] == N_TRAIN
    perm = np.random.default_rng(B21.SEED).permutation(N_TRAIN); order = [int(i) for i in perm if int(i) not in k12]
    assert dn == set(order[:545]) and df == set(order[545:1090])
    assert all(len(v) == 3 for v in ir["refs"].values())
    # seeds = SEED + job index; first answers
    idx = {key(j): n for n, j in enumerate(JOBS)}
    for r in jm:
        if "failed" not in r:
            assert r["seed"] == B21.SEED + idx[r["key"]], (r["key"], r["seed"])
    given = {key(j): j["a0"] for j in JOBS if j["a0_given"]}
    # candidates: first = a0, distinct after norm, complete jobs per shard, arrays match rows
    by = {}
    for c in cm:
        by.setdefault(c["key"], []).append(c)
    norm = g["norm"]
    for r in jm:
        cs = by.get(r["key"], [])
        if "failed" in r:
            assert not cs; continue
        assert [c["ci"] for c in cs] == list(range(r["n_cands"])) and cs[0]["is_first"] and cs[0]["text"] == r["a0"]
        if r["key"] in given:
            assert r["a0"] == given[r["key"]]
        assert len({norm(c["text"]) for c in cs}) == len(cs) and all(c["shard"] == r["shard"] for c in cs)
        if part == "test":
            assert "ve" in r and "q" in r
        else:
            assert "ve" not in r and "q" not in r
    for s in sorted(out.glob("feat_*.npz")):
        z = np.load(s)
        rows = [c["ckey"] for c in cm if c["shard"] == s.name]
        assert list(z["ckeys"]) == rows and z["hid"].shape == (len(rows), 3, H) and z["hid"].dtype == np.float16
        firsts = [r["key"] for r in jm if r["shard"] == s.name and "failed" not in r]
        assert list(z["jkeys"]) == firsts and z["img"].shape == (len(firsts), H)
    # judge: every candidate without a stored mark, nothing else
    need = {c["ckey"] for c in cm if not (c["is_first"] and c["key"] in given)}
    assert {r["ckey"] for r in jd} == need and len(jd) == len(need), (len(jd), len(need))
    meta = json.load(open(out / "k21_meta.json"))
    assert meta["jobs_done"] == n_exp and meta["unjudged"] == 0 and meta["generation_config"]["top_k"] == 1
    assert "K21_COMPLETE" in log and "SMOKE_OK" in log and "EMBED_OK" in log and "DATA_OK" in log
    two = np.mean([r.get("n_cands", 0) >= 2 for r in jm])
    return jm, cm, jd, two, meta


# ------------------------------------------------------------------ K22: the two confirmation notebooks
import build_k25_qwen_notebooks as B22  # noqa: E402  (K25 Qwen notebooks)


def run22(part, tag):
    nb = HERE / B22.PARTS[part]
    cells = [c for c in json.loads(nb.read_text())["cells"] if c["cell_type"] == "code"]
    g = {"__name__": "__main__"}; buf = io.StringIO()
    with redirect_stdout(buf):
        for n, c in enumerate(cells):
            s = "\n".join(("pass  # " + l) if l.lstrip().startswith("!") else l for l in "".join(c["source"]).splitlines())
            exec(compile(s, f"{tag}-cell{n}", "exec"), g)
    return g, buf.getvalue()


def load22(part):
    out = Path(f"/kaggle/working/K25_{part}_outputs")
    return (out, [json.loads(l) for l in open(out / "jobs.jsonl")], [json.loads(l) for l in open(out / "cands.jsonl")],
            [json.loads(l) for l in open(out / "judge.jsonl")])


def check22(part, g, log):
    out, jm, cm, jd = load22(part)
    n_items = 273 if part == "fresh4a" else 272
    JOBS = g["JOBS"]; key = g["key"]
    assert len(JOBS) == len(jm) == n_items * 7 == len({r["key"] for r in jm}), (len(JOBS), len(jm))
    assert all(r["split"] == part and not r["a0_given"] for r in jm)
    ir = json.load(open(out / "items_refs.json")); k12 = set(B21.k12_items())
    perm = np.random.default_rng(B21.SEED).permutation(N_TRAIN); order = [int(i) for i in perm if int(i) not in k12]
    f3 = sorted(order[1635:2180])
    assert ir["draw"]["fresh4a"] == f3[:273] and ir["draw"]["fresh4b"] == f3[273:]
    assert set(ir["draw"]["new"]) == set(order[:545]) and set(ir["draw"]["fresh2"]) == set(order[545:1090])
    assert not (set(f3) & (set(order[:1635]) | k12))
    assert {r["item"] for r in jm} == set(ir["draw"][part])
    idx = {key(j): n for n, j in enumerate(JOBS)}
    for r in jm:
        if "failed" not in r:
            assert r["seed"] == B21.SEED + idx[r["key"]] and "ve" not in r and "q" not in r
    by = {}
    for c in cm:
        by.setdefault(c["key"], []).append(c)
    for r in jm:
        cs = by.get(r["key"], [])
        if "failed" in r:
            assert not cs; continue
        assert [c["ci"] for c in cs] == list(range(r["n_cands"])) and cs[0]["text"] == r["a0"]
    for s in sorted(out.glob("feat_*.npz")):
        z = np.load(s); rows = [c["ckey"] for c in cm if c["shard"] == s.name]
        assert list(z["ckeys"]) == rows and z["hid"].shape == (len(rows), 3, H)
    assert {r["ckey"] for r in jd} == {c["ckey"] for c in cm} and len(jd) == len(cm)      # nothing stored: all judged
    meta = json.load(open(out / "k21_meta.json"))
    assert meta["jobs_done"] == n_items * 7 and meta["unjudged"] == 0
    assert "K25_COMPLETE" in log and "K21_COMPLETE" not in log and not Path("/kaggle/working/K21_train_new_outputs").exists()
    return jm, cm, jd


summary = {}
for part, fail in (("fresh4a", {"fail_gen_at": 9, "fail_sample_at": 15}), ("fresh4b", {"fail_sample_at": 12, "nrs_raises": True})):
    fresh_dirs(); STATE.update(fwd=0, gen=0, greedy=0, fail_gen_at=-1, fail_sample_at=-1, nrs_raises=False, judged=0); STATE.update(fail)
    CLOCK.update(step=0.0, off=0.0)
    g, log = run22(part, f"{part}-run1")
    jm, cm, jd = check22(part, g, log)
    summary[part] = {"jobs": len(jm), "cands": len(cm), "judged": len(jd), "failed": sum("failed" in r for r in jm),
                     "sample_failed": sum(bool(r.get("sample_failed")) for r in jm)}
    print("run1 ok", part, summary[part], flush=True)
    if part == "fresh4a":
        RUN1 = {r["key"]: r for r in jm}
    keep = __import__("os").environ.get("K25_SIM_KEEP")
    if keep:
        shutil.copytree(f"/kaggle/working/K25_{part}_outputs", Path(keep) / part, dirs_exist_ok=True)

# time guard + resume (fresh4a)
fresh_dirs(); STATE.update(fwd=0, gen=0, greedy=0, fail_gen_at=9, fail_sample_at=15, nrs_raises=False, judged=0)
CLOCK.update(step=25.0, off=0.0)                       # the 8.5 h guard trips after about 1,200 jobs
g, log = run22("fresh4a", "fresh4a-partial")
assert "TIME_GUARD" in log and "K25_PARTIAL" in log, log[-400:]
out, jm1, cm1, jd1 = load22("fresh4a")
assert 0 < len(jm1) < 273 * 7
for r in jm1:
    assert r.get("samples") == RUN1[r["key"]].get("samples") and r.get("a0") == RUN1[r["key"]].get("a0")
prev = Path("/kaggle/input/prev/K25_fresh4a_outputs"); prev.mkdir(parents=True)
for f in out.iterdir():
    shutil.copy(f, prev / f.name)
shutil.rmtree("/kaggle/working"); Path("/kaggle/working").mkdir(parents=True)
STATE.update(fwd=0, gen=0, greedy=0, fail_gen_at=-1, fail_sample_at=-1, judged=0); CLOCK.update(step=0.0, off=0.0)
g2, log2 = run22("fresh4a", "fresh4a-resume")
assert "RESUMED" in log2
jm2, cm2, jd2 = check22("fresh4a", g2, log2)
assert STATE["greedy"] == 273 * 7 - len(jm1) + 1
for r in jm2:
    assert r.get("samples") == RUN1[r["key"]].get("samples")
print("resume ok | partial", len(jm1), "| redone", 273 * 7 - len(jm1))
print("K25_SIM_OK", json.dumps(summary))
