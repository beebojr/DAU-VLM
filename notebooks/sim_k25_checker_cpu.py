# K25 checker notebooks: sim_k24_cpu.py run on the stand-in notebook built from K22 fresh3a outputs.
"""CPU simulation of the two K24 checker notebooks (V4 Track C): every code cell runs with a stub Idefics3 checker,
processor, datasets and LAVE (harness of sim_k23_cpu.py).

Checks the plumbing only: embeds; references against K21's (mismatch stops); every stored answer checked exactly once in
K21's order; the conversation is sliced so the candidate tokens and the yes/no position are right (both template forms);
one own answer per question-version; shards hold complete jobs; LAVE marks every own answer; the time guard gives PARTIAL
and a resume redoes nothing; the notebook never loads Qwen.
Usage: python notebooks/sim_k24_cpu.py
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
import build_k24_checker_notebooks as B24  # noqa: E402
# --- K25 checker plumbing test: the stand-in notebook built from K22's fresh3a outputs (already-seen data)
B23.K21_OUT = ROOT / "results/innovation/K22_outputs"
B23.EXPECTED["fresh3a"] = (1911, 7714)
B24.PARTS.clear(); B24.PARTS["fresh3a"] = "K25_checker_fresh3a_kaggle.ipynb"

H, NL, V, IMG_ID, EOS = 64, 32, 300, 99, 2
WORD = {"yes": 10, " yes": 11, "Yes": 12, " Yes": 13, "no": 20, " no": 21, "No": 22, " No": 23}
STATE = {"fwd": 0, "gen": 0, "judged": 0, "alt_template": False}


class Batch(dict):
    def to(self, *_a, **_k):
        return self


def _text_ids(t):
    return [200 + (ord(c) % 90) for c in t]


class Tok:
    unk_token_id, pad_token_id, eos_token_id = 0, 1, EOS

    def encode(self, w, add_special_tokens=False):
        return [WORD[w]] if w in WORD else _text_ids(w)

    def convert_tokens_to_ids(self, w):
        return 3 if w == "<end_of_utterance>" else 0

    def decode(self, t, clean_up_tokenization_spaces=True):
        return "3"

    def batch_decode(self, x, skip_special_tokens=True):
        return [" two\nextra"]


class ImgProc:
    do_image_splitting = True


class Proc:
    tokenizer = Tok(); image_processor = ImgProc()

    def apply_chat_template(self, m, tokenize=False, add_generation_prompt=True):
        assert not tokenize
        sep = "" if STATE["alt_template"] else " "
        out = "<|begin_of_text|>"
        for t in m:
            txt = "".join("<image>" if c["type"] == "image" else c["text"] for c in t["content"])
            out += ("User:" + txt if t["role"] == "user" else "Assistant:" + sep + txt) + "<end_of_utterance>\n"
        if add_generation_prompt:
            out += "Assistant:" + ("\n" if STATE["alt_template"] else "")
        return out

    def __call__(self, text, images, return_tensors):
        assert len(text) == 1 and len(images) == 1 and len(images[0]) == 1
        assert self.image_processor.do_image_splitting is False, "image splitting must be off"
        im = images[0][0]; k = max(1, (im.size[0] * im.size[1]) // 400)
        t = text[0]; assert t.count("<image>") == 1
        a, b = t.split("<image>")
        return Batch(input_ids=torch.tensor([_text_ids(a) + [IMG_ID] * k + _text_ids(b)]))


class Cfg:
    def __init__(self):
        self.text_config = type("TC", (), {"hidden_size": H, "num_hidden_layers": NL})()


class Out:
    def __init__(self, logits, hs=None):
        self.logits, self.hidden_states = logits, hs


class FakeChecker:
    device = "cpu"

    def __init__(self):
        self.config = Cfg(); self.generation_config = type("GC", (), {"eos_token_id": [EOS]})()

    def eval(self):
        return self

    def parameters(self):
        return iter([torch.zeros(1)])

    def __call__(self, input_ids, output_hidden_states=False, **_):
        STATE["fwd"] += 1
        L = input_ids.shape[1]
        g = torch.Generator().manual_seed(int(input_ids.sum()) % 10_000)
        lg = torch.randn(1, L, V, generator=g); lg[0, -1, 12] += 9.0; lg[0, -1, 22] += 9.0   # yes/no dominate
        hs = tuple(torch.randn(1, L, H, generator=g) for _ in range(NL + 1)) if output_hidden_states else None
        return Out(lg, hs)

    def generate(self, input_ids, max_new_tokens, do_sample, **_):
        assert not do_sample and max_new_tokens == B24.MAX_NEW
        STATE["gen"] += 1
        return torch.cat([input_ids, torch.tensor([[7, 8, EOS]])], 1)


fake_tf = types.ModuleType("transformers"); fake_tf.__version__ = "sim"
fake_tf.AutoModelForImageTextToText = type("M", (), {"from_pretrained": staticmethod(lambda mid, **k: (assert_id(mid), FakeChecker())[1])})
fake_tf.AutoProcessor = type("P", (), {"from_pretrained": staticmethod(lambda mid, **k: (assert_id(mid), Proc())[1])})


def assert_id(mid):
    assert mid == B24.CHECKER, f"loaded {mid}: the checker notebook must load only {B24.CHECKER}"


class _T5:
    def to(self, *_):
        return self

    def eval(self):
        return self


fake_tf.AutoTokenizer = type("AT", (), {"from_pretrained": staticmethod(lambda *a, **k: Tok())})
fake_tf.T5ForConditionalGeneration = type("T5", (), {"from_pretrained": staticmethod(lambda *a, **k: _T5())})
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
REFS = {}
for p in ["fresh3a"]:
    REFS.update(json.load(open(B23.K21_OUT / p / "items_refs.json"))["refs"])
DSREFS = {("val" if k.split("|")[0] in ("partA", "partB") else "train", int(k.split("|")[1])): v for k, v in REFS.items()}
RNG = np.random.default_rng(3)
BREAK_REFS = {"on": False}


class FakeDS:
    def __init__(self, split):
        self.split = split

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
for name, m in (("transformers", fake_tf), ("datasets", fake_ds), ("lave", lave), ("lave_ft5", lave_ft5)):
    m.__spec__ = importlib.machinery.ModuleSpec(name, None); sys.modules[name] = m
sys.modules.pop("qwen_vl_utils", None)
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
    cells = [c for c in json.loads((HERE / B24.PARTS[part]).read_text())["cells"] if c["cell_type"] == "code"]
    src = "\n".join("".join(c["source"]) for c in cells)
    assert "Qwen2_5_VL" not in src and "qwen_vl_utils" not in src, "the checker notebook must not use Qwen"
    g = {"__name__": "__main__"}; buf = io.StringIO()
    with redirect_stdout(buf):
        for n, c in enumerate(cells):
            s = "\n".join(("pass  # " + l) if l.lstrip().startswith("!") else l for l in "".join(c["source"]).splitlines())
            exec(compile(s, f"{tag}-cell{n}", "exec"), g)
    return g, buf.getvalue()


def fresh_dirs():
    shutil.rmtree("/kaggle", ignore_errors=True); Path("/kaggle/working").mkdir(parents=True)


def load_out(part):
    out = Path(f"/kaggle/working/K25_checker_{part}_outputs")
    cm = [json.loads(l) for l in open(out / "checker.jsonl")]
    om = [json.loads(l) for l in open(out / "own.jsonl")]
    jf = out / "judge_own.jsonl"
    jd = [json.loads(l) for l in open(jf)] if jf.exists() else []
    return out, cm, om, jd


def check_full(part, log):
    out, cm, om, jd = load_out(part)
    jobs, _ = B23.part_jobs(part)
    exp = [f"{k}|{ci}" for k, cs, _ in jobs for ci in range(len(cs))]
    got = [c["ckey"] for c in cm]
    assert got == exp and len(set(got)) == len(got), (len(got), len(exp))
    assert [r["key"] for r in om] == [k for k, _, _ in jobs] and all(r["own"] == "two" for r in om)
    texts = {f"{k}|{ci}": c for k, cs, _ in jobs for ci, c in enumerate(cs)}
    for c in cm:
        assert c["prefix_ok"] and c["finite"] and c["n_answer"] == len(texts[c["ckey"]]) + 1, c   # " " + candidate
        assert 0.5 < c["p_yes"] + c["p_no"] <= 1.0
    for s in sorted(out.glob("chk_*.npz")):
        z = np.load(s); rows = [c["ckey"] for c in cm if c["shard"] == s.name]
        assert list(z["ckeys"]) == rows and z["hchk"].shape == (len(rows), 2, H) and z["hchk"].dtype == np.float16
        keys = {r.rsplit("|", 1)[0] for r in rows}
        assert keys == {r["key"] for r in om if r["shard"] == s.name}
    assert len(jd) == len(jobs) and {r["key"] for r in jd} == {k for k, _, _ in jobs}
    meta = json.load(open(out / "k24_meta.json"))
    assert meta["jobs_done"] == len(jobs) and meta["prefix_mismatch"] == 0 and meta["checker"] == B24.CHECKER
    for mk in ("EMBED_OK", "CHECKER_OK", "DATA_OK", "SMOKE_OK", "CHECK_DONE", "JUDGE_DONE", "K24_CHECKER_COMPLETE"):
        assert mk in log, mk
    return cm, om, jd


summary = {}
for part in B24.PARTS:
    fresh_dirs(); STATE.update(fwd=0, gen=0, judged=0); CLOCK.update(step=0.0, off=0.0)
    g, log = run(part, f"{part}-run1")
    cm, om, jd = check_full(part, log)
    assert STATE["fwd"] == len(cm) + 1 and STATE["gen"] == len(om) + 1, (STATE, len(cm), len(om))
    # the other template form (no space after "Assistant:", newline in the generation prompt) slices the same candidate
    g["model"] = FakeChecker(); STATE["alt_template"] = True
    t_p, t_f, t_v = g["texts"]("q?", "red car")
    assert t_f.endswith("red car") and t_v.startswith(t_f) and t_f.startswith(t_p) and not t_p.endswith(" ")
    STATE["alt_template"] = False
    summary[part] = {"answers": len(cm), "own": len(om), "marked": len(jd)}
    if part == "fresh3a":
        RUN1 = {c["ckey"]: c for c in cm}
    print("run1 ok", part, summary[part], flush=True)
    keep = __import__("os").environ.get("K24_SIM_KEEP")
    if keep:
        shutil.copytree(f"/kaggle/working/K25_checker_{part}_outputs", Path(keep) / f"K25_checker_{part}_outputs", dirs_exist_ok=True)

fresh_dirs(); BREAK_REFS["on"] = True
try:
    run("fresh3a", "refs-mismatch"); raise SystemExit("reference mismatch was not caught")
except AssertionError as e:
    assert "references differ" in str(e)
BREAK_REFS["on"] = False

fresh_dirs(); STATE.update(fwd=0, gen=0); CLOCK.update(step=25.0, off=0.0)
g, log = run("fresh3a", "partial")
assert "TIME_GUARD" in log and "K24_CHECKER_PARTIAL" in log, log[-400:]
out, cm1, om1, _ = load_out("fresh3a")
assert 0 < len(cm1) < 7714 and {c["key"] for c in cm1} == {r["key"] for r in om1}
for c in cm1:
    assert c["xv"] == RUN1[c["ckey"]]["xv"] and c["xs1"] == RUN1[c["ckey"]]["xs1"]
prev = Path("/kaggle/input/prev/K25_checker_fresh3a_outputs"); prev.mkdir(parents=True)
for f in out.iterdir():
    shutil.copy(f, prev / f.name)
shutil.rmtree("/kaggle/working"); Path("/kaggle/working").mkdir(parents=True)
STATE.update(fwd=0, gen=0); CLOCK.update(step=0.0, off=0.0)
g2, log2 = run("fresh3a", "resume")
assert "RESUMED" in log2
check_full("fresh3a", log2)
assert STATE["fwd"] == 7714 - len(cm1) + 1, (STATE, len(cm1))
print("resume ok | partial", len(cm1), "| redone", 7714 - len(cm1))
print("K25_CHECKER_SIM_OK", json.dumps(summary))
