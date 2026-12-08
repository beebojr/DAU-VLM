"""CPU simulation of K06_VSE_replication_kaggle.ipynb: runs every code cell in order with stub models.

Checks the plumbing (embeds, generation loop, checkpoint format, LAVE batching + parsing, NLI -> signals, analysis,
bundle), not the models. Usage: python notebooks/sim_k06_cpu.py <notebook> [n_items]
"""
import json
import random
import sys
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image

NB = Path(sys.argv[1])
N_ITEMS = int(sys.argv[2]) if len(sys.argv) > 2 else 545
rng = random.Random(0)
VOCAB = ["dog", "a dog", "cat", "The cat is sleeping.", "red", "blue", "two", "three", "A man riding a horse",
         "skateboard", "frisbee", "kitchen"]


# ------------------------------------------------------------------ fake Qwen + processor
class Batch(dict):
    def to(self, *_a, **_k):
        return self

    def __getattr__(self, k):
        return self[k]


class FakeTok:
    pad_token_id, eos_token_id, unk_token_id = 0, 1, 2

    def __call__(self, a, b=None, return_tensors=None, truncation=None, padding=None, max_length=None):
        n = len(a) if isinstance(a, list) else 1
        return Batch(input_ids=torch.full((n, 7), 5), attention_mask=torch.ones((n, 7), dtype=torch.long),
                     _pairs=list(zip(a, b)) if b is not None else None)

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=True):
        return self.batch_decode(torch.as_tensor([list(ids)]))[0]

    def batch_decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=True):
        if ids.dim() == 1:                     # transformers 5 behaviour: a 1-D tensor is ONE sequence
            return " ".join(self.batch_decode(ids.unsqueeze(1)))
        out = []
        for row in ids:
            toks = [int(t) for t in row if int(t) not in (0, 1)]
            out.append(" ".join(VOCAB[t - 10] if t >= 10 else str(t - 2) for t in toks if t >= 3))
        return out

    def convert_tokens_to_ids(self, w):
        return 3


class FakeProcessor:
    tokenizer = FakeTok()

    def apply_chat_template(self, m, tokenize=False, add_generation_prompt=True):
        return "<chat>" + m[0]["content"][1]["text"]

    def __call__(self, text, images, videos, padding, return_tensors):
        assert len(text) == len(images)
        return Batch(input_ids=torch.full((len(text), 12), 5), attention_mask=torch.ones((len(text), 12)))

    def batch_decode(self, gen, skip_special_tokens=True):
        return self.tokenizer.batch_decode(gen)


class FakeParam:
    device = torch.device("cpu")


class FakeQwen:
    device = torch.device("cpu")

    def eval(self):
        return self

    def parameters(self):
        return [FakeParam()]

    def generate(self, input_ids, attention_mask=None, max_new_tokens=8, do_sample=False, temperature=1.0, **_):
        B = input_ids.shape[0]
        gen = torch.zeros((B, max_new_tokens), dtype=torch.long)
        for b in range(B):
            k = 0 if not do_sample else rng.randrange(len(VOCAB))
            gen[b, 0] = 10 + k
            if rng.random() < 0.02:
                gen[b, :] = 10 + k                     # a truncated answer (no padding) now and then
            else:
                gen[b, 1] = 1
        return torch.cat([input_ids, gen], dim=1)


class QwenCls:
    @staticmethod
    def from_pretrained(*a, **k):
        return FakeQwen()


class AutoProcessor:
    @staticmethod
    def from_pretrained(*a, **k):
        return FakeProcessor()


# ------------------------------------------------------------------ fake T5 judge
class T5Gen:
    def __init__(self, seq):
        self.sequences = seq


class FakeT5:
    device = torch.device("cpu")

    def to(self, *_a, **_k):
        return self

    def eval(self):
        return self

    def generate(self, input_ids, attention_mask, max_new_tokens, return_dict_in_generate, **_):
        B = input_ids.shape[0]
        seq = torch.zeros((B, 6), dtype=torch.long)
        for b in range(B):
            seq[b, 1:3] = 7                           # rationale tokens
            seq[b, 3] = rng.choice([3, 4, 5])         # '1' / '2' / '3'  (token t -> str(t - 2))
            seq[b, 4] = 1                             # eos
        return T5Gen(seq)


class T5Cls:
    @staticmethod
    def from_pretrained(*a, **k):
        return FakeT5()


class AutoTokenizer:
    @staticmethod
    def from_pretrained(*a, **k):
        return FakeTok()


# ------------------------------------------------------------------ fake DeBERTa NLI
class NLIOut:
    def __init__(self, logits):
        self.logits = logits


class FakeNLI:
    config = types.SimpleNamespace(id2label={0: "CONTRADICTION", 1: "NEUTRAL", 2: "ENTAILMENT"}, _commit_hash="sim")

    def eval(self):
        return self

    def to(self, **_k):
        return self

    def __call__(self, input_ids, attention_mask, _pairs):
        L = torch.zeros((len(_pairs), 3))
        for k, (p, h) in enumerate(_pairs):
            same = p.split()[-1] == h.split()[-1]
            L[k] = torch.tensor([0.0, 0.0, 8.0] if same else [8.0, 0.0, 0.0])
        return NLIOut(L)


class NLICls:
    @staticmethod
    def from_pretrained(*a, **k):
        return FakeNLI()


fake_tf = types.ModuleType("transformers")
fake_tf.__version__ = "sim"
fake_tf.Qwen2_5_VLForConditionalGeneration = QwenCls
fake_tf.AutoProcessor = AutoProcessor
fake_tf.BitsAndBytesConfig = lambda **k: k
fake_tf.AutoTokenizer = AutoTokenizer
fake_tf.T5ForConditionalGeneration = T5Cls
fake_tf.AutoModelForSequenceClassification = NLICls
sys.modules["transformers"] = fake_tf
qvu = types.ModuleType("qwen_vl_utils")
qvu.process_vision_info = lambda ms: ([m[0]["content"][0]["image"] for m in ms], None)
sys.modules["qwen_vl_utils"] = qvu
fake_ds = types.ModuleType("datasets")


def load_from_disk(_p):
    img = Image.fromarray(np.full((32, 48, 3), 120, np.uint8))
    return [{"image": img, "question": f"What is item {i}?", "direct_answers": str(["dog"] * 10)}
            for i in range(1145)]


fake_ds.load_from_disk = load_from_disk
sys.modules["datasets"] = fake_ds
import importlib.machinery, subprocess
for _m in (fake_tf, qvu, fake_ds):
    _m.__spec__ = importlib.machinery.ModuleSpec(_m.__name__, None)
subprocess.run = lambda *a, **k: None
torch.cuda.device_count = lambda: 2
torch.cuda.empty_cache = lambda: None
Path("/kaggle/input/sim/aokvqa_val").mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ run the cells
cells = [c for c in json.loads(NB.read_text())["cells"] if c["cell_type"] == "code"]
g = {"__name__": "__main__"}
for n, c in enumerate(cells):
    src = "".join(c["source"])
    src = "\n".join(("pass  # " + l) if l.lstrip().startswith("!") else l for l in src.splitlines())
    if n == 2:                                       # after the embed cell: shrink the item range for speed
        src += f"\nK.ITEMS = range(600, 600 + {N_ITEMS})"
    print(f"--- cell {n}")
    exec(compile(src, f"cell{n}", "exec"), g)
print("SIM_OK", g["rep"]["verdict"], g["rep"]["n_used"])
