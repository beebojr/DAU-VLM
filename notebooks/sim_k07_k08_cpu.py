"""CPU simulation of K07 / K08 / K09: runs every code cell in order with stub models (transformers-5 decode semantics).

Checks the plumbing only (embeds, extras loop, checkpoint files, candidate building, judge batching + parsing, the
a0-vs-candidate consistency check, K08's cell order and model hand-off), not the models.
Usage: python notebooks/sim_k07_k08_cpu.py <notebook> [n_items]
"""
import hashlib
import importlib.machinery
import json
import os
import random
import shutil
import subprocess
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
V = 40
EMBEDDED = Path("/kaggle/working/k06b/k06b_answers.jsonl")
CALLS = {"generate_scores": 0, "forward": 0, "t5_rows": 0, "img_total": 0, "img_clean": 0, "answerability": 0, "max_side": 0}
# K08 failure injection (SIM_FAIL=1): the 9th fp16 sampling call (after the smoke test) returns NaN logits (-> FiniteGuard must fire, the item is
# redone in fp32), and the 2nd fp16 extras call returns NaN scores (-> extras redone in fp32). fp32 models never fail.
FAIL = os.environ.get("SIM_FAIL") == "1"
EVENTS = {"fp16_sample_calls": 0, "fp16_score_calls": 0, "guard_fired": 0, "fp32_loads": 0, "fp16_loads": 0, "fp32_calls": 0}


class Batch(dict):
    def to(self, *_a, **_k):
        return self

    def __getattr__(self, k):
        return self[k]


def h(s):
    return int(hashlib.md5(s.encode()).hexdigest(), 16)


class FakeTok:
    pad_token_id, eos_token_id, unk_token_id = 0, 1, None

    def __call__(self, a, b=None, return_tensors=None, truncation=None, padding=None, max_length=None):
        a = a if isinstance(a, list) else [a]
        ids = torch.tensor([[3 + h(x) % 97] * 7 for x in a])   # the prompt's content decides the fake judge's score
        return Batch(input_ids=ids, attention_mask=torch.ones_like(ids),
                     _pairs=list(zip(a, b)) if b is not None else None)

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=True):
        return self.batch_decode(torch.as_tensor([list(ids)]))[0]

    def batch_decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=True):
        ids = torch.as_tensor(ids) if not isinstance(ids, list) else ids
        if isinstance(ids, torch.Tensor) and ids.dim() == 1:   # transformers 5: a 1-D tensor is ONE sequence
            return " ".join(self.batch_decode(ids.unsqueeze(1)))
        out = []
        for row in ids:
            toks = [int(t) for t in row if int(t) not in (0, 1)]
            out.append(" ".join(VOCAB[t - 10] if 10 <= t < 10 + len(VOCAB) else str(t - 2) for t in toks if t >= 3))
        return out

    def convert_tokens_to_ids(self, w):
        return {"yes": 30, " yes": None, "Yes": 31, " Yes": None, "no": 32, " no": None, "No": 33, " No": None}.get(w)


LAST = {"prompt": ""}


class FakeProcessor:
    tokenizer = FakeTok()

    def apply_chat_template(self, m, tokenize=False, add_generation_prompt=True):
        return "<chat>" + m[0]["content"][1]["text"]

    def __call__(self, text, images, videos, padding, return_tensors):
        assert len(text) == len(images), (len(text), len(images))
        for im in images:                         # K09 check: which images reach the model
            CALLS["img_total"] += 1
            CALLS["img_clean"] += int(np.asarray(im.convert("RGB")).tobytes() == CLEAN_BYTES)
            CALLS["max_side"] = max(CALLS["max_side"], max(im.size))   # K16: photos must arrive shrunk
        LAST["prompt"] = text[0]
        return Batch(input_ids=torch.full((len(text), 12), 5), attention_mask=torch.ones((len(text), 12)),
                     image_grid_thw=torch.tensor([[1, 2, 3]] * len(text)))   # K13: resized picture 42 x 28

    def batch_decode(self, gen, skip_special_tokens=True):
        return self.tokenizer.batch_decode(gen)


class FakeParam:
    device = torch.device("cpu")


class GenOut:
    def __init__(self, sequences, scores):
        self.sequences, self.scores = sequences, scores


class FakeQwen:
    device = torch.device("cpu")

    def __init__(self, fp32=False):
        self.fp32 = fp32

    def eval(self):
        return self

    def parameters(self):
        return [FakeParam()]

    def generate(self, input_ids, attention_mask=None, max_new_tokens=8, do_sample=False, temperature=1.0,
                 output_scores=False, return_dict_in_generate=False, logits_processor=None, **_):
        B = input_ids.shape[0]
        if self.fp32:
            EVENTS["fp32_calls"] += 1
        bad = False
        if FAIL and not self.fp32:
            if do_sample:
                EVENTS["fp16_sample_calls"] += 1; bad = EVENTS["fp16_sample_calls"] == 9
            if return_dict_in_generate:
                EVENTS["fp16_score_calls"] += 1; bad = bad or EVENTS["fp16_score_calls"] == 2
        if logits_processor is not None:
            sc0 = torch.randn(B, V)
            if bad:
                sc0[0, 0] = float("nan")
            try:
                for lp in logits_processor:
                    sc0 = lp(input_ids, sc0)
            except FloatingPointError:
                EVENTS["guard_fired"] += 1
                raise
        gen = torch.zeros((B, max_new_tokens), dtype=torch.long)
        for b in range(B):
            k = 0 if not do_sample else rng.randrange(len(VOCAB))
            gen[b, 0] = 10 + k
            gen[b, 1] = 1
            if "bbox" in LAST["prompt"] and max_new_tokens >= 6:      # K13 grounding: "3 4 28 23" in resized pixels
                gen[b, :5] = torch.tensor([5, 6, 30, 25, 1])
            elif "list up to three" in LAST["prompt"]:                # K13 sub-questions: one line
                gen[b, 0] = 10 + 8
        seq = torch.cat([input_ids, gen], dim=1)
        if return_dict_in_generate:
            CALLS["generate_scores"] += 1
            sc = [torch.randn(B, V) for _ in range(max_new_tokens)]
            if bad:
                sc[0][0, :] = float("nan")
            return GenOut(seq, sc)
        return seq

    def __call__(self, input_ids=None, attention_mask=None, **_):
        if "Can this question be answered" in LAST["prompt"]:   # K16: answerability pass, counted apart from extras
            CALLS["answerability"] += 1
            return types.SimpleNamespace(logits=torch.randn(input_ids.shape[0], input_ids.shape[1], V))
        CALLS["forward"] += 1
        return types.SimpleNamespace(logits=torch.randn(input_ids.shape[0], input_ids.shape[1], V))


class QwenCls:
    @staticmethod
    def from_pretrained(*a, **k):
        f32 = k.get("torch_dtype") == torch.float32
        EVENTS["fp32_loads" if f32 else "fp16_loads"] += 1
        return FakeQwen(fp32=f32)


class AutoProcessor:
    @staticmethod
    def from_pretrained(*a, **k):
        return FakeProcessor()


class FakeT5:
    device = torch.device("cpu")

    def to(self, *_a, **_k):
        return self

    def eval(self):
        return self

    def generate(self, input_ids, attention_mask, max_new_tokens, return_dict_in_generate, **_):
        B = input_ids.shape[0]
        CALLS["t5_rows"] += B
        seq = torch.zeros((B, 6), dtype=torch.long)
        for b in range(B):
            seq[b, 1:3] = 7
            seq[b, 3] = 3 + int(input_ids[b, 0]) % 3      # deterministic in the prompt: '1' / '2' / '3'
            seq[b, 4] = 1
        return types.SimpleNamespace(sequences=seq)


class T5Cls:
    @staticmethod
    def from_pretrained(*a, **k):
        return FakeT5()


class AutoTokenizer:
    @staticmethod
    def from_pretrained(*a, **k):
        return FakeTok()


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
        for k, (p, q) in enumerate(_pairs):
            L[k] = torch.tensor([0.0, 0.0, 8.0] if p.split()[-1] == q.split()[-1] else [8.0, 0.0, 0.0])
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
class LogitsProcessor:
    pass
class LogitsProcessorList(list):
    pass
fake_tf.LogitsProcessor, fake_tf.LogitsProcessorList = LogitsProcessor, LogitsProcessorList
fake_tf.AutoTokenizer = AutoTokenizer
fake_tf.T5ForConditionalGeneration = T5Cls
fake_tf.AutoModelForSequenceClassification = NLICls
sys.modules["transformers"] = fake_tf
qvu = types.ModuleType("qwen_vl_utils")


def process_vision_info(ms):
    if ms and isinstance(ms[0], dict):          # one conversation (K01's build_inputs / self-check)
        ms = [ms]
    return [m[0]["content"][0]["image"] for m in ms], None


qvu.process_vision_info = process_vision_info
sys.modules["qwen_vl_utils"] = qvu
fake_ds = types.ModuleType("datasets")


CLEAN_ARR = np.random.default_rng(5).integers(40, 200, size=(32, 48, 3), dtype=np.uint8)   # textured, so blur shows
CLEAN_BYTES = CLEAN_ARR.tobytes()


def load_from_disk(_p):
    img = Image.fromarray(CLEAN_ARR)
    qs = {}
    src = EMBEDDED if EMBEDDED.exists() else Path(os.environ.get("SIM_QUESTIONS", "/nonexistent"))
    if src.exists():                            # the dataset must hold the same questions as K06b's answers
        qs = {r["item"]: r["question"] for r in map(json.loads, open(src))}
    return [{"image": img, "question": qs.get(i, f"What is item {i}?"), "direct_answers": str(["dog"] * 10)}
            for i in range(1145)]


fake_ds.load_from_disk = load_from_disk


class _FakeTrain(list):                          # K12: the A-OKVQA train split, stubbed (17,056 rows like the real one)
    column_names = ["image", "question_id", "question", "choices", "correct_choice_idx", "direct_answers",
                    "difficult_direct_answer", "rationales"]


class _FakeVizWiz(list):                         # K16: lmms-lab/VizWiz-VQA val, stubbed (4,319 rows; big phone photos)
    column_names = ["question_id", "image", "question", "answers", "category"]


def load_dataset(name, split):
    if name == "lmms-lab/VizWiz-VQA":
        assert split == "val", split
        big = Image.fromarray(np.random.default_rng(6).integers(30, 220, size=(1200, 900, 3), dtype=np.uint8))
        cats = ["other", "yes/no", "number", "unanswerable"]
        return _FakeVizWiz({"question_id": f"VizWiz_val_{i:08d}.jpg", "image": big, "question": f"What is in photo {i}?",
                            "answers": (["unanswerable"] * 10 if i % 4 == 3 else ["dog"] * 10), "category": cats[i % 4]}
                           for i in range(4319))
    assert name == "HuggingFaceM4/A-OKVQA" and split == "train", (name, split)
    img = Image.fromarray(CLEAN_ARR)
    return _FakeTrain({"image": img, "question": f"What is train item {i}?", "direct_answers": ["dog"] * 10}
                      for i in range(17056))


fake_ds.load_dataset = load_dataset
sys.modules["datasets"] = fake_ds
for _m in (fake_tf, qvu, fake_ds):
    _m.__spec__ = importlib.machinery.ModuleSpec(_m.__name__, None)
subprocess.run = lambda *a, **k: None
torch.cuda.device_count = lambda: 2
torch.cuda.empty_cache = lambda: None
shutil.rmtree("/kaggle/working", ignore_errors=True)
Path("/kaggle/working").mkdir(parents=True)
Path("/kaggle/input/sim/aokvqa_val").mkdir(parents=True, exist_ok=True)

cells = [c for c in json.loads(NB.read_text())["cells"] if c["cell_type"] == "code"]
g = {"__name__": "__main__"}
for n, c in enumerate(cells):
    src = "".join(c["source"])
    src = "\n".join(("pass  # " + l) if l.lstrip().startswith("!") else l for l in src.splitlines())
    if 'print("EMBED_OK' in src:
        if "K09" in NB.name:                     # K09: keep its Part-B list, only the first N of it
            src += f"\nK.ITEMS = list(K.ITEMS)[:{N_ITEMS}]"
        else:
            src += f"\nK.ITEMS = range(600, 600 + {N_ITEMS})"
        if "recs = [json.loads" in src:          # K07: keep the first N items, and make the a0 judge file the fake's
            src += (f"\nrecs = recs[:{N_ITEMS}]\n"
                    "import json as _j\n")
    if "FRESH_ITEMS" in src:                     # K12: keep the first N of the fresh draw
        src += f"\nK.ITEMS = FRESH[:{N_ITEMS}]; K.SMOKE = FRESH[:5]"
    print(f"--- cell {n}")
    exec(compile(src, f"cell{n}", "exec"), g)
    if 'print("EMBED_OK' in src and "recs = [json.loads" in src:
        # the real a0 judge came from Flan-T5-XL; give it the fake judge's (deterministic) scores instead
        tok = FakeTok()
        lave_mod_path = "/kaggle/working/lave"
        sys.path.insert(0, lave_mod_path)
        from lave import LaveBase  # noqa: E402

        lb = LaveBase(demos_file=f"{lave_mod_path}/data/lave_demos.json",
                      binary_demos_file=f"{lave_mod_path}/data/lave_demos_binary.json")
        fake = []
        for r in g["recs"]:
            pid = int(tok([lb.build_prompt(r["a0"], r["refs"], r["question"])])["input_ids"][0, 0])
            fake.append({"item": r["item"], "score": (float(3 + pid % 3 - 2) - 1) / 2})
        json.dump(fake, open(g["A0_JUDGE"], "w"))

if "K13" in NB.name:                             # K13 writes its own files; check them and stop
    A_ = [json.loads(l) for l in open(Path(g["OUT"]) / "k13_actions.jsonl")]
    J_ = json.load(open(Path(g["OUT"]) / "k13_judge.json"))
    assert len(A_) == N_ITEMS and all(a["crop"] and a["a_zoom"] is not None and a["subqs"] for a in A_), A_[0]
    assert len(J_) == 2 * N_ITEMS and all(j["score"] in (0.0, 0.5, 1.0) for j in J_)
    print("SIM_OK", NB.name, "| actions", len(A_), "| judged", len(J_), "| crop", A_[0]["crop"], "| subqs", A_[0]["subqs"])
    sys.exit(0)
xf = Path(g["OUT"]) / "decision_extras.jsonl"
rj = Path(g["OUT"]) / "retry_judge.json"
X = [json.loads(l) for l in open(xf)]
R = json.load(open(rj))
assert len(X) == N_ITEMS and sorted(x["item"] for x in X) == sorted(g["K"].ITEMS)
assert all(0 <= x["p_yes"] <= 1 for x in X) and all(np.isfinite(x["mean_logp"]) for x in X)
assert len(R) >= N_ITEMS and len({(r["item"], r["answer"]) for r in R}) == len(R)
_redo = sum(bool(x.get("fp32")) for x in X)               # extras items computed twice (fp16 failed, fp32 redone)
resumed = N_ITEMS - (CALLS["generate_scores"] - _redo)              # items taken from attached partial files
assert CALLS["generate_scores"] == CALLS["forward"] and 0 <= resumed < N_ITEMS, CALLS
print("RESUMED_IN_SIM", resumed)
if "K09" in NB.name or "K14" in NB.name:         # every model call after the smoke test must see the edited image (K14 added 6 Nov)
    assert CALLS["img_clean"] <= 30 and CALLS["img_total"] > 2 * N_ITEMS, CALLS   # extras alone give 2 per item
    print("K09_IMAGES_DEGRADED_OK", CALLS["img_clean"], "clean-image calls (smoke test) of", CALLS["img_total"])
if "K14" in NB.name and (Path(g["OUT"]) / "k14_quality.csv").exists():   # K14 shown variants: quality features
    import csv as _c
    Qr = list(_c.DictReader(open(Path(g["OUT"]) / "k14_quality.csv")))
    assert len(Qr) == 2 * N_ITEMS and {r["tag"] for r in Qr} == {"clean", "shown"}, len(Qr)
    print("K14_QUALITY_OK", len(Qr))
if any(k in NB.name for k in ("K16", "K17", "K18")):   # K16/K17/K18: shrunk photos, answerability, labels (7-8 Nov)
    import csv as _c
    assert 0 < CALLS["max_side"] <= 640, CALLS["max_side"]
    Qa = list(_c.DictReader(open(Path(g["OUT"]) / "k16_answerability.csv")))
    Qq = list(_c.DictReader(open(Path(g["OUT"]) / "k16_quality.csv")))
    Lb = list(_c.DictReader(open(Path(g["OUT"]) / "k16_labels.csv")))
    assert len(Qa) == len(Qq) == len(Lb) == N_ITEMS and CALLS["answerability"] == N_ITEMS, (len(Qa), CALLS)
    assert all(0 <= float(r["q"]) <= 1 for r in Qa)
    assert {r["category"] for r in Lb} <= {"other", "yes/no", "number", "unanswerable"}
    assert all(int(r["width"]) <= 640 and int(r["height"]) <= 640 for r in Lb)
    print("K16_OK | largest photo side", CALLS["max_side"], "| answerability", len(Qa), "| labels", len(Lb))
print("EVENTS", EVENTS)
if FAIL and ("K08" in NB.name or "K09" in NB.name):
    ans = [json.loads(l) for l in open(next(Path(g["OUT"]).glob("k0*_answers.jsonl")))]
    f32 = [r["item"] for r in ans if r.get("fp32")]
    assert EVENTS["guard_fired"] >= 1 and f32, (EVENTS, f32)
    assert EVENTS["fp32_loads"] >= 2 and EVENTS["fp16_loads"] >= 1 + EVENTS["fp32_loads"], EVENTS   # every swap restores fp16
    assert all(x["p_yes"] == x["p_yes"] for x in X) and any(x.get("fp32") for x in X), "extras fallback not exercised"
    print("FAIL_PATH_OK fp32 answer items", f32)
print("CALLS", CALLS)
print("SIM_OK", NB.name, "| extras", len(X), "| retry candidates", len(R), "| outputs", sorted(os.listdir(g["OUT"])))
