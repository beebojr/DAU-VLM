"""CPU simulation of the two K23 re-check notebooks (V4 step 1): every code cell runs with a stub Qwen, processor,
datasets and LAVE (harness pattern of sim_k22_cpu.py).

Checks the plumbing only, not the model:
- embeds and hashes; the references check against K21's (and that a mismatch stops the run);
- every stored K21 answer is re-checked exactly once, in K21's job and candidate order, with candidate texts unchanged;
- the suffix is appended after the answer and the prefix check passes;
- s1_tf is computed on the answer tokens only, P(yes) and P(no) from K15's token sets at the last position;
- shards hold complete jobs and their arrays match the rows (hver [n, 3, H] fp16, m20 [n, 64] fp32);
- the LAVE re-mark covers exactly the 4,087 stored first answers (TRAIN-K20 only; none in TRAIN-new);
- the time guard gives PARTIAL, and a rerun with that output attached resumes without redoing or duplicating anything.
Usage: python notebooks/sim_k23_cpu.py
"""
import importlib.machinery
import io
import json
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
import build_k23_recheck_notebooks as B23  # noqa: E402

H, NL, V, IMG_ID, EOS = 64, 28, 300, 99, 2
VOCAB = {"yes": 10, " yes": 11, "Yes": 12, " Yes": 13, "no": 20, " no": 21, "No": 22, " No": 23}
STATE = {"fwd": 0, "judged": 0, "texts": []}


class Batch(dict):
    def to(self, *_a, **_k):
        return self


def _text_ids(t):
    return [200 + (ord(c) % 90) for c in t]


class Tok:
    unk_token_id, pad_token_id, eos_token_id = 0, 1, EOS

    def convert_tokens_to_ids(self, w):
        return VOCAB.get(w, 0)

    def decode(self, t, clean_up_tokenization_spaces=True):
        return "3"


class Proc:
    tokenizer = Tok()

    def apply_chat_template(self, m, tokenize=False, add_generation_prompt=True):
        return "<sys>" + m[0]["content"][1]["text"] + "<asst>"

    def __call__(self, text, images, videos, return_tensors, padding=None):
        assert len(images) == len(text) == 1
        im = images[0]; k = max(1, (im.size[0] * im.size[1]) // 400)
        return Batch(input_ids=torch.tensor([[5, 6] + [IMG_ID] * k + _text_ids(text[0])]), pix=torch.tensor(np.asarray(im).mean()))


class Cfg:
    image_token_id, hidden_size, num_hidden_layers = IMG_ID, H, NL


class Out:
    def __init__(self, logits, hs=None):
        self.logits, self.hidden_states = logits, hs


class FakeQwen:
    device = "cpu"; config = Cfg()
    generation_config = type("GC", (), {"eos_token_id": [EOS]})()

    def eval(self):
        return self

    def parameters(self):
        return iter([torch.zeros(1)])

    def __call__(self, input_ids, pix=None, output_hidden_states=False, **_):
        STATE["fwd"] += 1
        L = input_ids.shape[1]
        g = torch.Generator().manual_seed(int(input_ids.sum()) % 10_000)
        lg = torch.randn(1, L, V, generator=g)
        hs = tuple(torch.randn(1, L, H, generator=g) for _ in range(NL + 1)) if output_hidden_states else None
        return Out(lg, hs)

    def generate(self, *a, **k):
        raise AssertionError("the re-check notebook must not generate")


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
        STATE["texts"].append(a)
        return f"{q}|{a}"

    def generate(self, prompts):
        STATE["judged"] += len(prompts)
        return torch.tensor([[0, 7, EOS] for _ in prompts])


lave_ft5.LaveFT5 = LaveFT5

REFS = {}
for p in B23.PARTS:
    REFS.update(json.load(open(B23.K21_OUT / p / "items_refs.json"))["refs"])
DSREFS = {("val" if k.split("|")[0] in ("partA", "partB") else "train", int(k.split("|")[1])): v for k, v in REFS.items()}
RNG = np.random.default_rng(3)
BREAK_REFS = {"on": False}


class FakeDS:
    def __init__(self, split):
        self.split = split

    def __len__(self):
        return 1145 if self.split == "val" else 17056

    def __getitem__(self, k):
        i = int(k); w, h = 30 + i % 7, 20 + i % 5
        im = Image.fromarray(RNG.integers(0, 255, size=(h, w, 3), dtype=np.uint8))
        refs = list(DSREFS.get((self.split, i), ["x"]))
        if BREAK_REFS["on"]:
            refs = refs[::-1] + ["changed"]
        return {"image": im, "question": f"q {i}?", "direct_answers": refs}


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


def fake_time():
    CLOCK["off"] += CLOCK["step"]
    return _real_time() + CLOCK["off"]


_time.time = fake_time


def run(part, tag):
    cells = [c for c in json.loads((HERE / B23.PARTS[part]).read_text())["cells"] if c["cell_type"] == "code"]
    g = {"__name__": "__main__"}; buf = io.StringIO()
    with redirect_stdout(buf):
        for n, c in enumerate(cells):
            s = "\n".join(("pass  # " + l) if l.lstrip().startswith("!") else l for l in "".join(c["source"]).splitlines())
            exec(compile(s, f"{tag}-cell{n}", "exec"), g)
    return g, buf.getvalue()


def fresh_dirs():
    shutil.rmtree("/kaggle", ignore_errors=True); Path("/kaggle/working").mkdir(parents=True)


def load_out(part):
    out = Path(f"/kaggle/working/K23_recheck_{part}_outputs")
    cm = [json.loads(l) for l in open(out / "recheck.jsonl")]
    jf = out / "judge_first.jsonl"
    jd = [json.loads(l) for l in open(jf)] if jf.exists() else []
    return out, cm, jd


def check_full(part, g, log):
    out, cm, jd = load_out(part)
    jobs, _ = B23.part_jobs(part)
    exp = [f"{k}|{ci}" for k, cs, _ in jobs for ci in range(len(cs))]
    got = [c["ckey"] for c in cm]
    assert sorted(got) == sorted(exp) and len(got) == len(set(got)), (len(got), len(exp))
    assert got == exp, "order differs from K21's job / candidate order"
    assert all(c["prefix_ok"] and c["finite"] and c["n_answer"] > 0 and 0 <= c["p_yes"] <= 1 and 0 <= c["p_no"] <= 1 for c in cm)
    for s in sorted(out.glob("rchk_*.npz")):
        z = np.load(s); rows = [c["ckey"] for c in cm if c["shard"] == s.name]
        assert list(z["ckeys"]) == rows and z["hver"].shape == (len(rows), 3, H) and z["hver"].dtype == np.float16
        assert z["m20"].shape == (len(rows), 64) and z["m20"].dtype == np.float32
        keys = {r.rsplit("|", 1)[0] for r in rows}
        for kk in keys:                                     # complete jobs per shard
            assert {c["shard"] for c in cm if c["key"] == kk} == {s.name}
    n_first = sum(1 for _, _, gv in jobs if gv)
    if part == "train_k20set":
        assert n_first == 4087 and len(jd) == 4087 and {r["ckey"] for r in jd} == {f"{k}|0" for k, _, gv in jobs if gv}
        texts = {f"{k}|0": cs[0] for k, cs, gv in jobs if gv}
        assert all(r["text"] == texts[r["ckey"]] for r in jd)
    else:
        assert n_first == 0 and not jd
    meta = json.load(open(out / "k23_meta.json"))
    assert meta["jobs_done"] == len(jobs) and meta["prefix_mismatch"] == 0 and meta["verify"] == B23.VERIFY
    assert "K23_RECHECK_COMPLETE" in log and "SMOKE_OK" in log and "EMBED_OK" in log and "DATA_OK" in log
    return cm, jd


summary = {}
for part in B23.PARTS:
    fresh_dirs(); STATE.update(fwd=0, judged=0, texts=[]); CLOCK.update(step=0.0, off=0.0)
    g, log = run(part, f"{part}-run1")
    # the suffix really follows the answer, and s1 uses only the answer tokens
    g["model"] = FakeQwen()                                # the notebook frees the model after the loop
    ex = g["JOBS"][0]; v, n_p, n_f, ok = g["_tf_inputs_v"](g["picture"](ex), "q?", ex["cands"][0])
    assert ok and v["input_ids"].shape[1] == n_f + len(B23.SUFFIX) and n_f - n_p == len(ex["cands"][0])
    cm, jd = check_full(part, g, log)
    summary[part] = {"answers": len(cm), "first_answers_marked": len(jd), "forward_passes": STATE["fwd"]}
    assert STATE["fwd"] == len(cm) + 1                     # one pass per answer + the smoke test
    if part == "train_new":
        RUN1 = {c["ckey"]: c for c in cm}
    print("run1 ok", part, summary[part], flush=True)
    keep = __import__("os").environ.get("K23_SIM_KEEP")
    if keep:
        shutil.copytree(f"/kaggle/working/K23_recheck_{part}_outputs", Path(keep) / f"K23_recheck_{part}_outputs", dirs_exist_ok=True)

# references differ from K21's -> STOP
fresh_dirs(); BREAK_REFS["on"] = True
try:
    run("train_new", "refs-mismatch"); raise SystemExit("reference mismatch was not caught")
except AssertionError as e:
    assert "references differ" in str(e)
BREAK_REFS["on"] = False

# time guard + resume (train_new)
fresh_dirs(); STATE.update(fwd=0, judged=0); CLOCK.update(step=25.0, off=0.0)
g, log = run("train_new", "partial")
assert "TIME_GUARD" in log and "K23_RECHECK_PARTIAL" in log, log[-400:]
out, cm1, _ = load_out("train_new")
assert 0 < len(cm1) < 15272
for c in cm1:
    assert c["p_yes"] == RUN1[c["ckey"]]["p_yes"] and c["s1_tf_v"] == RUN1[c["ckey"]]["s1_tf_v"]
prev = Path("/kaggle/input/prev/K23_recheck_train_new_outputs"); prev.mkdir(parents=True)
for f in out.iterdir():
    shutil.copy(f, prev / f.name)
shutil.rmtree("/kaggle/working"); Path("/kaggle/working").mkdir(parents=True)
STATE.update(fwd=0); CLOCK.update(step=0.0, off=0.0)
g2, log2 = run("train_new", "resume")
assert "RESUMED" in log2
cm2, _ = check_full("train_new", g2, log2)
assert STATE["fwd"] == 15272 - len(cm1) + 1, (STATE["fwd"], len(cm1))
print("resume ok | partial", len(cm1), "| redone", 15272 - len(cm1))
print("K23_SIM_OK", json.dumps(summary))
