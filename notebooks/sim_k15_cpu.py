"""CPU simulation of K15 (answerability notebook): runs every code cell with stub Qwen / processor / datasets.

Checks the plumbing only: embeds and their hashes, the question checks against both A-OKVQA splits, the fresh draw,
the yes/no token sets, all 3,272 passes, non-finite handling (one injected), the CSV, and resuming from a partial
output attached as input. Not the model.
Usage: python notebooks/sim_k15_cpu.py [notebook]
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

NB = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "K15_answerability_kaggle.ipynb"
STATE = {"calls": 0, "nan_at": 7}
VOCAB = {"yes": 10, " yes": 11, "Yes": 12, " Yes": 13, "no": 20, " no": 21, "No": 22, " No": 23}


class Batch(dict):
    def to(self, *_a, **_k):
        return self


class Tok:
    unk_token_id = 0

    def convert_tokens_to_ids(self, w):
        return VOCAB.get(w, 0)


class Proc:
    tokenizer = Tok()

    def apply_chat_template(self, m, tokenize=False, add_generation_prompt=True):
        assert m[0]["content"][1]["text"].endswith("Answer yes or no:")
        return m[0]["content"][1]["text"]

    def __call__(self, text, images, videos, padding, return_tensors):
        assert isinstance(images[0], Image.Image)
        return Batch(seed=abs(hash((text[0], np.asarray(images[0]).tobytes()[:64]))) % 1000)


class Out:
    def __init__(self, logits):
        self.logits = logits


class FakeQwen:
    device = "cpu"

    def eval(self):
        return self

    def parameters(self):
        return iter([torch.zeros(1)])

    def __call__(self, seed=0, **_):
        STATE["calls"] += 1
        lg = torch.randn(1, 3, 40, generator=torch.Generator().manual_seed(int(seed)))
        if STATE["calls"] == STATE["nan_at"]:
            lg[0, -1, 5] = float("nan")
        return Out(lg)


fake_tf = types.ModuleType("transformers")
fake_tf.__version__ = "sim"
fake_tf.Qwen2_5_VLForConditionalGeneration = type("Q", (), {"from_pretrained": staticmethod(lambda *a, **k: FakeQwen())})
fake_tf.AutoProcessor = type("P", (), {"from_pretrained": staticmethod(lambda *a, **k: Proc())})
qvu = types.ModuleType("qwen_vl_utils")
qvu.process_vision_info = lambda m: ([m[0]["content"][0]["image"]], None)
fake_ds = types.ModuleType("datasets")
IMG = Image.fromarray(np.random.default_rng(5).integers(40, 200, size=(32, 48, 3), dtype=np.uint8))
G = {}


def _rows(n, qs):
    return [{"image": IMG, "question": qs.get(i, f"q{i}?")} for i in range(n)]


def load_dataset(name, split):
    assert name == "HuggingFaceM4/A-OKVQA"
    items = G["ITEMS"]
    if split == "validation":
        return _rows(1145, dict(map(tuple, items["val_partB"])))
    assert split == "train"
    return _rows(17056, dict(map(tuple, items["fresh"])))


fake_ds.load_dataset = load_dataset
fake_ds.load_from_disk = lambda p: (_ for _ in ()).throw(AssertionError("should not be needed"))
for name, m in (("transformers", fake_tf), ("qwen_vl_utils", qvu), ("datasets", fake_ds)):
    m.__spec__ = importlib.machinery.ModuleSpec(name, None); sys.modules[name] = m
subprocess.run = lambda *a, **k: None
torch.cuda.device_count = lambda: 2


def run(tag):
    cells = [c for c in json.loads(NB.read_text())["cells"] if c["cell_type"] == "code"]
    g = G; g.clear(); g["__name__"] = "__main__"
    for n, c in enumerate(cells):
        s = "\n".join(("pass  # " + l) if l.lstrip().startswith("!") else l for l in "".join(c["source"]).splitlines())
        exec(compile(s, f"{tag}-cell{n}", "exec"), g)
    return g


shutil.rmtree("/kaggle", ignore_errors=True); Path("/kaggle/working").mkdir(parents=True)
g = run("run1")
csvp = Path("/kaggle/working/K15_outputs/k15_answerability.csv")
lines = csvp.read_text().splitlines()
assert len(lines) == 3273, len(lines)
assert sum(',True' in l for l in lines) == 1, "exactly one injected non-finite pass"
assert Path("/kaggle/working/K15_outputs.zip").exists()
# resume: a partial output (first 1000 rows) attached as input; the new run must finish the rest
part = Path("/kaggle/working/K15_outputs/k15_answerability.jsonl").read_text().splitlines()[:1000]
shutil.rmtree("/kaggle/working"); Path("/kaggle/working").mkdir(parents=True)
Path("/kaggle/input/prev").mkdir(parents=True); Path("/kaggle/input/prev/k15_answerability.jsonl").write_text("\n".join(part) + "\n")
STATE["calls"] = 0; STATE["nan_at"] = -1
run("run2")
assert STATE["calls"] == 2272 + 6, STATE["calls"]          # 2,272 remaining passes + 6 smoke passes
assert len(csvp.read_text().splitlines()) == 3273
print("K15_SIM_OK")
