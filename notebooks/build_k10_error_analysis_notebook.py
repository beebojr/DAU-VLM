"""Build K10: error analysis with the pictures (CPU-only Kaggle notebook; no GPU, no model).

  python notebooks/build_k10_error_analysis_notebook.py

Embeds D02's Part-B outcome table (results/decision/D02/D02_examples.csv) and code/stress_images.py. On Kaggle it reads
the images from the attached dataset beebojr/aokvqa-val and draws:
  * one page per outcome of the three-way rule (answered right, answered wrong, abstained although a0 was right,
    abstained and a0 was wrong, tried again): up to 12 questions each, picked at random with seed 20261101, shown with
    question, the model's answer a0, the reference answers, U and the outcome;
  * one page showing what the K09 conditions (blur, occlusion, low light) do to four example images.
Descriptive only: nothing here is tested or fitted. Output: K10_outputs.zip (PNG + PDF pages and a CSV index).
"""
from __future__ import annotations

import base64
import hashlib
import json
import pathlib
import zlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "K10_error_analysis_kaggle.ipynb"
FILES = {"D02_examples.csv": ROOT / "results/decision/D02/D02_examples.csv",
         "code/stress_images.py": ROOT / "code/stress_images.py"}


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(keepends=True)}


def build():
    blobs = {k: p.read_bytes() for k, p in FILES.items()}
    hashes = {k: hashlib.sha256(b).hexdigest() for k, b in blobs.items()}
    payload = {k: base64.b64encode(zlib.compress(b, 9)).decode() for k, b in blobs.items()}
    cells = [
        md("""
# K10 — error analysis with the pictures (D02, 7B, test questions)

**Why.** The thesis reports numbers for the answer / try again / abstain rule. This notebook shows *what those
decisions look like*: for each outcome, real test questions with their image, the model's answer, the reference answers
and the uncertainty score U. It also shows the three hard-image conditions used by K09. Descriptive only.

**Run settings.** Accelerator **None (CPU)**, Internet **off is fine**, **Add Input → dataset `beebojr/aokvqa-val`**.
**Save Version → Save & Run All (Commit)**. Expected ≈ 5 min *(est.)*. No GPU quota is used.

**Markers:** `EMBED_OK`, `DATASET_OK`, `PAGE …`, `K10_COMPLETE`. Send back `K10_outputs.zip`.

Built by `notebooks/build_k10_error_analysis_notebook.py`.
"""),
        md("## 0. Embedded files (zlib + sha256-verified)"),
        code(f"""
import base64, hashlib, json, os, pathlib, sys, zlib, glob, textwrap, csv, shutil
PAYLOAD = {json.dumps(payload)}
HASHES = {json.dumps(hashes, indent=1)}
W = pathlib.Path("/kaggle/working"); OUT = W / "K10_outputs"; OUT.mkdir(parents=True, exist_ok=True)
for rel, b64 in PAYLOAD.items():
    data = zlib.decompress(base64.b64decode(b64))
    assert hashlib.sha256(data).hexdigest() == HASHES[rel], f"corrupt embed: {{rel}}"
    p = W / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(data)
    print(HASHES[rel][:12], len(data), "B", p)
sys.path.insert(0, str(W / "code"))
from stress_images import degrade, CONDITIONS
rows = list(csv.DictReader(open(W / "D02_examples.csv", encoding="utf-8")))
print("EMBED_OK |", len(rows), "test questions")
"""),
        md("## 1. The dataset (same order as every other run: item i = row i)"),
        code("""
from datasets import load_from_disk
cands = sorted(glob.glob("/kaggle/input/**/aokvqa_val", recursive=True))
assert cands, "Add Input -> dataset beebojr/aokvqa-val"
ds = load_from_disk(cands[0]); assert len(ds) == 1145, len(ds)
for r in rows[:20]:
    assert ds[int(r["item"])]["question"] == r["question"], ("dataset order differs", r["item"])
print("DATASET_OK", cands[0], len(ds))
"""),
        md("""
## 2. Outcome pages
Outcome of the three-way rule (P3) for each test question: *answered right*, *answered wrong* (the costly mistakes),
*abstained, a0 was right* (missed chances), *abstained, a0 was wrong* (good refusals), *tried again* (all of them).
Up to 12 per page, chosen at random with seed 20261101 and shown from most to least certain (lowest U first).
"""),
        code("""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
INK, MUTED = "#1f1f1e", "#6b6a64"

def outcome(r):
    a, right = r["P3_action"], r["a0_right"] == "True"
    if a == "answer": return "answered_right" if right else "answered_wrong"
    if a == "abstain": return "abstained_a0_right" if right else "abstained_a0_wrong"
    return "tried_again"

TITLES = {"answered_right": "Answered, and the answer was right",
          "answered_wrong": "Answered, but the answer was wrong (the costly mistakes)",
          "abstained_a0_right": "Abstained, although the answer would have been right (missed chances)",
          "abstained_a0_wrong": "Abstained, and the answer would have been wrong (good refusals)",
          "tried_again": "Tried again (majority of 10 samples given instead of a0)"}
groups = {k: [r for r in rows if outcome(r) == k] for k in TITLES}
print({k: len(v) for k, v in groups.items()})
rng = np.random.default_rng(20261101)
index = []

def tile(ax, r, img):
    ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color(MUTED)
    from collections import Counter
    cnt = Counter(r["refs"].split("; "))                       # the 10 annotators' answers, grouped
    refs = [f"{k} ×{v}" if v > 1 else k for k, v in cnt.most_common()]
    lines = textwrap.wrap("Q: " + r["question"], 42)[:3] + [f"a0: {r['a0']}  ({'right' if r['a0_right'] == 'True' else 'wrong'})"]
    if r["P3_action"] == "retry":
        lines.append(f"tried again: {r['retry_answer']}  ({'right' if r['retry_right'] == 'True' else 'wrong'})")
    lines += textwrap.wrap("refs: " + ", ".join(refs[:5]) + (" …" if len(refs) > 5 else ""), 46)[:2]
    lines.append(f"U = {float(r['U']):.2f}   item {r['item']}")
    ax.set_title("\\n".join(lines), fontsize=7, color=INK, loc="left")

for k, title in TITLES.items():
    g = groups[k]
    if not g:
        print("PAGE", k, "empty"); continue
    pick = sorted((g[i] for i in rng.choice(len(g), size=min(12, len(g)), replace=False)), key=lambda r: float(r["U"]))
    n = len(pick); cols = 3; rws = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rws, cols, figsize=(11, 4.1 * rws), dpi=150, squeeze=False)
    for ax in axes.flat: ax.axis("off")
    for ax, r in zip(axes.flat, pick):
        ax.axis("on"); tile(ax, r, ds[int(r["item"])]["image"].convert("RGB"))
        index.append({"page": k, **{c: r[c] for c in ("item", "question", "a0", "a0_right", "P3_action", "U", "refs")}})
    fig.suptitle(f"{title} — {len(g)} of {len(rows)} test questions; {n} shown", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    for ext in ("png", "pdf"): fig.savefig(OUT / f"K10_{k}.{ext}")
    plt.close(fig); print("PAGE", k, n)
with open(OUT / "K10_index.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(index[0])); w.writeheader(); w.writerows(index)
json.dump({k: len(v) for k, v in groups.items()}, open(OUT / "K10_counts.json", "w"), indent=1)
"""),
        md("## 3. What the K09 hard-image conditions look like (four test images, the exact functions K09 uses)"),
        code("""
show = [int(r["item"]) for r in rows[:4]]
fig, axes = plt.subplots(len(show), 1 + len(CONDITIONS), figsize=(11, 2.6 * len(show)), dpi=150, squeeze=False)
for i, item in enumerate(show):
    img = ds[item]["image"].convert("RGB")
    for j, (name, im) in enumerate([("clean", img)] + [(c, degrade(img, c, item)) for c in CONDITIONS]):
        ax = axes[i, j]; ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
        if i == 0: ax.set_title(name, fontsize=9, color=INK)
    axes[i, 0].set_ylabel(f"item {item}", fontsize=8, color=MUTED)
fig.tight_layout()
for ext in ("png", "pdf"): fig.savefig(OUT / f"K10_conditions.{ext}")
plt.close(fig); print("PAGE conditions", len(show))
"""),
        md("## Bundle"),
        code("""
shutil.make_archive(str(W / "K10_outputs"), "zip", OUT)
print(sorted(os.listdir(OUT)))
print("K10_COMPLETE")
"""),
    ]
    doc = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                        "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    OUT.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    size = OUT.stat().st_size
    assert size < 1_000_000
    print("wrote", OUT, f"{size / 1e6:.2f} MB", hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    build()
