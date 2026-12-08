"""CPU simulation of K20 (adapted from sim_k19_cpu.py) (self-diagnosis notebook): runs every code cell with stub Qwen / processor / datasets / LAVE.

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
NB = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "K20_final_kaggle.ipynb"
sys.path.insert(0, str(HERE))
import build_k20_final_notebook as BK  # noqa: E402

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


JOBS, REFS = BK.jobs(BK.UP / "K06b_run1", BK.UP)
QV = {(j["split"] if j["split"] != "partB" else "partA", j["item"]): j["question"] for j in JOBS}
RNG = np.random.default_rng(3)


class FakeDS:
    def __init__(self, split):
        self.split = split

    def __len__(self):
        return 20000

    def __getitem__(self, k):
        i = int(k); w, h = 30 + i % 7, 20 + i % 5
        im = Image.fromarray(RNG.integers(0, 255, size=(h, w, 3), dtype=np.uint8))
        return {"image": im, "question": QV.get((self.split, i), f"q {i}?"), "answers": ["red"] * 10}


def load_dataset(name, split):
    if name == "lmms-lab/VizWiz-VQA":
        return FakeDS("vizwiz")
    assert name == "HuggingFaceM4/A-OKVQA"
    return FakeDS("partA" if split == "validation" else "fresh")


fake_ds = types.ModuleType("datasets"); fake_ds.load_dataset = load_dataset
for name, m in (("transformers", fake_tf), ("qwen_vl_utils", qvu), ("datasets", fake_ds), ("lave", lave), ("lave_ft5", lave_ft5)):
    m.__spec__ = importlib.machinery.ModuleSpec(name, None); sys.modules[name] = m
subprocess.run = lambda *a, **k: None
torch.cuda.device_count = lambda: 2
torch.cuda.empty_cache = lambda: None
import shutil as _sh  # noqa: E402
_sh_make = _sh.make_archive


def run(tag):
    cells = [c for c in json.loads(NB.read_text())["cells"] if c["cell_type"] == "code"]
    g = {"__name__": "__main__"}
    for n, c in enumerate(cells):
        s = "\n".join(("pass  # " + l) if l.lstrip().startswith("!") else l for l in "".join(c["source"]).splitlines())
        exec(compile(s, f"{tag}-cell{n}", "exec"), g)
    return g


OUT = Path("/kaggle/working/K20_outputs")
shutil.rmtree("/kaggle", ignore_errors=True); Path("/kaggle/working").mkdir(parents=True)
STATE.update(fwd=0, gen=0, fail_gen_at=5)
g = run("run1")
meta = [json.loads(l) for l in open(OUT / "meta.jsonl")]
assert len(meta) == len(JOBS) == 273 * 7 + 272 + 545 * 7, len(meta)
assert [m["key"] for m in meta[:7]] == [g["key"](j) for j in JOBS[:7]]            # test first, in order
gen = [json.loads(l) for l in open(OUT / "gen_partB.jsonl")]
assert len(gen) == 819 and sum(r["a0"] is None for r in gen) == 1
assert sum(bool(m.get("gen_failed")) for m in meta) == 1
jb = json.load(open(OUT / "judge_partB_new.json")); assert len(jb) == 818
z = np.load(sorted(OUT.glob("hid_*.npz"))[0]); assert z["hid"].shape[1:] == (1, 3, H) and z["img"].shape[1:] == (3, H)
assert len(list((OUT / "photos/partB").glob("*.jpg"))) == 273 * 7 and len(list((OUT / "photos/vizwiz").glob("*.jpg"))) == 544
assert all("q" in m for m in meta if m.get("finite"))
fwd1 = STATE["fwd"]; print("run1 ok | forward passes", fwd1, "| generations", STATE["gen"])
# resume: keep 3 shards + the generations; the second run must redo only the rest
prev = Path("/kaggle/input/prev/K20_outputs"); prev.mkdir(parents=True)
keep = {f"hid_{k:03d}.npz" for k in range(3)}
for s in keep: shutil.copy(OUT / s, prev / s)
(prev / "meta.jsonl").write_text("".join(json.dumps(m) + "\n" for m in meta if m["shard"] in keep))
shutil.copy(OUT / "gen_partB.jsonl", prev / "gen_partB.jsonl")
shutil.rmtree("/kaggle/working"); Path("/kaggle/working").mkdir(parents=True)
STATE.update(fwd=0, gen=0, fail_gen_at=-1)
run("run2")
meta2 = [json.loads(l) for l in open(OUT / "meta.jsonl")]
assert len(meta2) == len(JOBS) and len({m["key"] for m in meta2}) == len(JOBS)
assert STATE["gen"] == 0, STATE["gen"]                          # generations reused
n_rest = len(JOBS) - 1200
assert STATE["fwd"] == 3 * n_rest + 6, (STATE["fwd"], n_rest)    # 3 passes per remaining job + 3 smoke jobs x 2 passes
print("K20_SIM_OK | run2 forward passes", STATE["fwd"])
