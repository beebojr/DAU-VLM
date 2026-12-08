"""Reference NLI run for the anchor diagnostic, executed in a SEPARATE process under transformers 4.46.3.

Usage: python anchor_ref_tf4.py SPEC.json OUT.json
  SPEC: {"model_id", "revision", "dtype", "max_length", "batch_size", "sets": {name: [[premise, hypothesis], ...]}}
Writes per set: token ids from the canonical SLOW sentencepiece tokenizer and from the fast one, and the logits
(computed with the slow tokenizer). Imports nothing from this project so it cannot share a defect with it.
"""
import json
import sys

import torch
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def main(spec_path, out_path):
    spec = json.load(open(spec_path))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    kw = {"revision": spec["revision"]}
    slow = AutoTokenizer.from_pretrained(spec["model_id"], use_fast=False, **kw)
    fast = AutoTokenizer.from_pretrained(spec["model_id"], use_fast=True, **kw)
    model, info = AutoModelForSequenceClassification.from_pretrained(spec["model_id"], output_loading_info=True, **kw)
    model.eval().to(device=dev, dtype=getattr(torch, spec["dtype"]))
    res = {"transformers": transformers.__version__, "torch": torch.__version__, "device": dev,
           "slow_tokenizer": type(slow).__name__, "fast_tokenizer": type(fast).__name__,
           "id2label": {str(k): v for k, v in model.config.id2label.items()},
           "missing": [str(k) for k in info.get("missing_keys", [])],
           "unexpected": [str(k) for k in info.get("unexpected_keys", [])],
           "mismatched": [str(k) for k in info.get("mismatched_keys", [])], "sets": {}}
    bs = int(spec["batch_size"])
    for name, pairs in spec["sets"].items():
        P, H = [p for p, _ in pairs], [h for _, h in pairs]
        logits = []
        with torch.no_grad():
            for s in range(0, len(P), bs):
                enc = slow(P[s:s + bs], H[s:s + bs], return_tensors="pt", truncation=True, padding=True,
                           max_length=int(spec["max_length"])).to(dev)
                logits += model(**enc).logits.float().cpu().tolist()
        res["sets"][name] = {"ids_slow": [list(map(int, slow(p, h)["input_ids"])) for p, h in pairs],
                             "ids_fast": [list(map(int, fast(p, h)["input_ids"])) for p, h in pairs],
                             "logits": logits}
    json.dump(res, open(out_path, "w"))
    print("REF_OK transformers", transformers.__version__, "| slow", res["slow_tokenizer"], "| device", dev)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
