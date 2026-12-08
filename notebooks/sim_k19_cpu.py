"""CPU simulation of K19 (self-diagnosis notebook): runs every code cell with stub Qwen / processor / datasets / LAVE.

Checks the plumbing only, not the model: embeds and hashes, the Part A question check, the Part B draw (2,684, disjoint
from K16-K18), teacher-forcing positions (prefix check, answer-token count, image-token mean), shard writing,
one injected generation failure, the judge cell, and resuming from a partial output attached as input.
Usage: python notebooks/sim_k19_cpu.py [notebook]
"""
import importlib.machinery
import json
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
NB = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "K19_self_diagnosis_kaggle.ipynb"
sys.path.insert(0, str(HERE))
import build_k19_self_diagnosis_notebook as BK  # noqa: E402

H, NL, V, IMG_ID, EOS = 16, 28, 300, 99, 2
VOCAB = {"yes": 10, " yes": 11, "Yes": 12, " Yes": 13, "no": 20, " no": 21, "No": 22, " No": 23}
STATE = {"fwd": 0, "gen": 0, "fail_gen_at": 5}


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
        im = images[0]; k = max(1, (im.size[0] * im.size[1]) // 400)
        ids = [5, 6] + [IMG_ID] * k + _text_ids(text[0])
        return Batch(input_ids=torch.tensor([ids]), pix=torch.tensor(np.asarray(im).mean()))

    def batch_decode(self, gen, skip_special_tokens=True):
        return ["".join(chr(97 + (t % 26)) for t in row.tolist() if t >= 200) + "\nmore" for row in gen]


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
        hs = tuple(torch.randn(1, L, H, generator=g) + float(pix or 0) / 255 for _ in range(NL + 1)) if output_hidden_states else None
        return Out(lg, hs)

    def generate(self, input_ids, max_new_tokens, do_sample, logits_processor, pix=None, **_):
        STATE["gen"] += 1
        if STATE["gen"] == STATE["fail_gen_at"]:
            raise FloatingPointError("non-finite logits")
        new = torch.tensor([[200 + (int(input_ids.sum()) % 7), 201, EOS]])
        return torch.cat([input_ids, new], 1)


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
        assert isinstance(refs, list) and a and q
        return f"{q}|{a}"

    def generate(self, prompts):
        return torch.tensor([[0, 7, EOS] for _ in prompts])


lave_ft5.LaveFT5 = LaveFT5
Tok.decode = lambda self, t, clean_up_tokenization_spaces=True: "3"

PART_A, USED = BK.part_a()
QA = {r["item"]: r["question"] for r in PART_A}
RNG = np.random.default_rng(3)


class FakeVW:
    def __init__(self):
        self.n = BK.N_VAL

    def __len__(self):
        return self.n

    def __getitem__(self, k):
        if isinstance(k, str):
            return {"question_id": [f"VizWiz_val_{i:08d}" for i in range(self.n)],
                    "question": [QA.get(i, f"what is item {i}?") for i in range(self.n)],
                    "category": ["unanswerable" if i % 3 == 0 else "other" for i in range(self.n)]}[k]
        i = int(k); w, h = 30 + i % 7, 20 + i % 5
        im = Image.fromarray(RNG.integers(0, 255, size=(h, w, 3), dtype=np.uint8))
        return {"image": im, "question": QA.get(i, f"what is item {i}?"), "answers": ["red"] * 10,
                "category": "other", "question_id": f"VizWiz_val_{i:08d}"}


fake_ds = types.ModuleType("datasets"); fake_ds.load_dataset = lambda name, split: FakeVW()
for name, m in (("transformers", fake_tf), ("qwen_vl_utils", qvu), ("datasets", fake_ds), ("lave", lave), ("lave_ft5", lave_ft5)):
    m.__spec__ = importlib.machinery.ModuleSpec(name, None); sys.modules[name] = m
subprocess.run = lambda *a, **k: None
torch.cuda.device_count = lambda: 2
torch.cuda.empty_cache = lambda: None
import urllib.request  # noqa: E402
urllib.request.urlopen = lambda *a, **k: (_ for _ in ()).throw(OSError("no internet in the simulation"))


def run(tag):
    cells = [c for c in json.loads(NB.read_text())["cells"] if c["cell_type"] == "code"]
    g = {"__name__": "__main__"}
    for n, c in enumerate(cells):
        s = "\n".join(("pass  # " + l) if l.lstrip().startswith("!") else l for l in "".join(c["source"]).splitlines())
        exec(compile(s, f"{tag}-cell{n}", "exec"), g)
    return g


OUT = Path("/kaggle/working/K19_outputs")
shutil.rmtree("/kaggle", ignore_errors=True); Path("/kaggle/working").mkdir(parents=True)
g = run("run1")
ma = [json.loads(l) for l in open(OUT / "meta_A.jsonl")]
mb = [json.loads(l) for l in open(OUT / "meta_B.jsonl")]
assert len(ma) == 1634 and len({m["item"] for m in ma}) == 1634, len(ma)
assert len(mb) == 2684 and not ({m["item"] for m in mb} & set(USED)), len(mb)
assert [m["item"] for m in mb][:5] == g["PART_B"][:5]
assert all(m["prefix_ok"] for m in ma) and all(m["n_answer"] == len(BK_a) for m, BK_a in
                                                 zip(ma, [r["a0"] for r in PART_A]) if m["n_answer"]), "teacher forcing positions"
assert sum(bool(m.get("gen_failed")) for m in mb) == 1, "exactly one injected generation failure"
sh = sorted(OUT.glob("hid_A_*.npz")); z = np.load(sh[0])
assert z["hid"].shape[1:] == (6, 3, H) and z["img"].shape[1:] == (3, H) and z["hid"].dtype == np.float16
assert sum(len(np.load(s)["items"]) for s in sh) == 1634
jb = json.load(open(OUT / "judge_B.json")); assert len(jb) == 2683 and all(j["score"] == 1.0 for j in jb)
assert np.isfinite([m["ve"] for m in ma if m["ve"] is not None]).all()
fwd1 = STATE["fwd"]
print("run1 ok | forward passes", fwd1, "| generations", STATE["gen"])

# resume: keep the first 3 Part A shards and 2 Part B shards (with their meta lines) as an attached input
prev = Path("/kaggle/input/prev/K19_outputs"); prev.mkdir(parents=True)
keepA = {f"hid_A_{k:03d}.npz" for k in range(3)}; keepB = {f"hid_B_{k:03d}.npz" for k in range(2)}
for s in keepA | keepB:
    shutil.copy(OUT / s, prev / s)
(prev / "meta_A.jsonl").write_text("".join(json.dumps(m) + "\n" for m in ma if m["shard"] in keepA))
(prev / "meta_B.jsonl").write_text("".join(json.dumps(m) + "\n" for m in mb if m["shard"] in keepB))
shutil.rmtree("/kaggle/working"); Path("/kaggle/working").mkdir(parents=True)
STATE.update(fwd=0, gen=0, fail_gen_at=-1)
run("run2")
ma2 = [json.loads(l) for l in open(OUT / "meta_A.jsonl")]; mb2 = [json.loads(l) for l in open(OUT / "meta_B.jsonl")]
assert len(ma2) == 1634 and len({m["item"] for m in ma2}) == 1634
assert len(mb2) == 2684 and len({m["item"] for m in mb2}) == 2684
remaining = (1634 - 600) * 2 + (2684 - 400) * 3 + 3 * 2          # photo + grey (+ answerability in B) + smoke
assert STATE["fwd"] == remaining, (STATE["fwd"], remaining)
assert sum(len(np.load(s)["items"]) for s in OUT.glob("hid_B_*.npz")) == 2684
print("K19_SIM_OK | run2 forward passes", STATE["fwd"])
