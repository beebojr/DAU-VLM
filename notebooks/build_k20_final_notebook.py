"""Build notebooks/K20_final_kaggle.ipynb (docs/K20_FINAL_DAUVLM_PREDECLARATION.md).

TEST: Part B's 273 A-OKVQA validation questions x 7 versions (clear, blur, covered, dark, and the three new-photo
versions). TRAIN: the 545 fresh train-split questions x 7 versions + Part A's 272 clear questions. First answers are
stored (K06b, K09, K12, K14) except Part B's three new-photo versions, which are generated here and judged by LAVE.
Per question-version: K19's teacher-forced photo pass (layer 20 hidden states, image-token means), grey-image pass and
answerability pass. Also exports Part B photos (7 versions) and the 544 K18 VizWiz photos as JPEG for the slides.

  python notebooks/build_k20_final_notebook.py [K06b_dir] [K09_runs_dir]
"""
from __future__ import annotations

import base64
import hashlib
import json
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))
import build_k19_self_diagnosis_notebook as K19  # noqa: E402

OUT_NB = ROOT / "notebooks/K20_final_kaggle.ipynb"
INNOV = ROOT / "results/innovation"
UP = Path("/mnt/user-data/uploads/Bachelor/notebooks/runs")
VERSIONS = ["clean", "blur", "occlude", "lowlight", "blur05", "occ025", "dark060"]
LAYERS = [20]
IMG_LAYERS = [0, 8, 16]
K14_DIR = {"blur": "K14_blur_outputs", "occlude": "K14_occlude_outputs", "lowlight": "K14_lowlight_outputs",
           "blur05": "K14_blur05_outputs", "occ025": "K14_occ025_outputs", "dark060": "K14_dark060_outputs"}


def _rows(path):
    return {json.loads(l)["item"]: json.loads(l) for l in open(path)}


def jobs(k06b_dir, k09_dir):
    pb = json.loads((ROOT / "results/stress/partB_items.json").read_text())
    pa = [i for i in range(600, 1145) if i not in set(pb)]
    k06 = _rows(Path(k06b_dir) / "k06b_answers.jsonl")
    out, refs = [], {}
    for i in pa:
        out.append({"split": "partA", "item": i, "version": "clean", "question": k06[i]["question"], "a0": k06[i]["a0"]})
    k12 = _rows(INNOV / "K12" / "k12_answers.jsonl")
    fresh = {v: _rows(INNOV / "K14" / d / f"k14_{v}_answers.jsonl") for v, d in K14_DIR.items()}
    for i in sorted(k12):
        out.append({"split": "fresh", "item": i, "version": "clean", "question": k12[i]["question"], "a0": k12[i]["a0"]})
        for v in VERSIONS[1:]:
            assert fresh[v][i]["question"] == k12[i]["question"]
            out.append({"split": "fresh", "item": i, "version": v, "question": k12[i]["question"], "a0": fresh[v][i]["a0"]})
    k09 = {c: _rows(Path(k09_dir) / f"K09_{c}" / f"k09_{c}_answers.jsonl") for c in ("blur", "occlude", "lowlight")}
    test = []
    for i in pb:
        q = k06[i]["question"]; refs[i] = k06[i]["refs"]
        test.append({"split": "partB", "item": i, "version": "clean", "question": q, "a0": k06[i]["a0"]})
        for c in ("blur", "occlude", "lowlight"):
            assert k09[c][i]["question"] == q
            test.append({"split": "partB", "item": i, "version": c, "question": q, "a0": k09[c][i]["a0"]})
        for v in ("blur05", "occ025", "dark060"):
            test.append({"split": "partB", "item": i, "version": v, "question": q, "a0": None})   # generated here
    assert len(test) == 273 * 7 and len(out) == 272 + 545 * 7
    return test + out, refs


def k18_items():
    return sorted(json.loads(l)["item"] for l in open(INNOV / "K18_scored" / "k18_vizwiz_answers.jsonl"))


def build(k06b_dir=UP / "K06b_run1", k09_dir=UP):
    J, refs = jobs(k06b_dir, k09_dir)
    vz = k18_items(); assert len(vz) == 544
    items = json.dumps({"jobs": J, "refs": {str(k): v for k, v in refs.items()}, "vizwiz_k18": vz},
                       ensure_ascii=False, sort_keys=True).encode()
    items_sha = hashlib.sha256(items).hexdigest()
    pay, hashes = K19.lave_payload()
    for rel in ("code/stress_images.py", "code/quality_v2.py"):
        b = (ROOT / rel).read_bytes(); pay[rel] = base64.b64encode(zlib.compress(b, 9)).decode(); hashes[rel] = hashlib.sha256(b).hexdigest()
    assert hashes["code/stress_images.py"].startswith("be593c2dd8f6") and hashes["code/quality_v2.py"].startswith("30532064f6fb")
    b64 = lambda b: base64.b64encode(zlib.compress(b, 9)).decode()  # noqa: E731
    md, code = K19.md, K19.code

    cells = [
        md(f"""
# K20 — the final DAU-VLM on clear, blurred, covered and dark photos

**Why.** One system, one set of numbers: the final DAU-VLM (K19's recipe) is tested on the same 273 questions that
gave "25.3% wrong, 50.9% when blurred", including what happens after a new photo. Rules:
`docs/K20_FINAL_DAUVLM_PREDECLARATION.md`, written before this notebook. **Nothing is fitted here.**

**What it does.** (1) New answers for the three new-photo versions of the 273 test questions (819 answers). (2) For
all 5,998 question-versions: the photo pass (hidden states), the grey-image pass and the answerability pass. (3) LAVE
labels for the 819 new answers. (4) Saves the test photos (7 versions) and the 544 VizWiz test photos as JPEG for the
slides.

**Run settings.** Accelerator **GPU T4 x2**, **Internet on**. No input dataset needed.
**Save Version → Save & Run All (Commit)**. Expected ≈ 4 h *(est.)*. If it stops, attach this notebook's output as
input and run again: it continues where it stopped.

**Markers:** `EMBED_OK`, `QWEN_OK fp16`, `DATA_OK`, `SMOKE_OK`, `GEN_DONE`, `ckpt …`, `FEATURES_DONE`, `JUDGE_DONE`,
`PHOTOS_DONE`, `K20_COMPLETE`. Send back the `K20_outputs` folder (about 0.4 GB, photos included) the same way as K19 (three zips are
fine).

Built by `notebooks/build_k20_final_notebook.py`.
"""),
        code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
import importlib.util, subprocess, sys, time, os, json, gc, glob, math
T0 = time.time()
need = [p for m, p in (("qwen_vl_utils", "qwen-vl-utils"), ("accelerate", "accelerate"), ("datasets", "datasets"))
        if importlib.util.find_spec(m) is None]
if need:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=True)
import torch, transformers
import numpy as np
print("installed:", need or "nothing")
print("python", sys.version.split()[0], "| torch", torch.__version__, "| transformers", transformers.__version__,
      "| GPUs", torch.cuda.device_count())
assert torch.cuda.device_count() >= 2, "turn on the GPU accelerator GPU T4 x2 (fp16 Qwen needs both GPUs)"
"""),
        md("## 0. Embedded files (zlib + sha256-verified): LAVE code, the damage edits, the job list"),
        code(f"""
import base64, hashlib, pathlib, zlib
PAYLOAD = {json.dumps(pay)}
HASHES = {json.dumps(hashes)}
for rel, b in PAYLOAD.items():
    data = zlib.decompress(base64.b64decode(b))
    assert hashlib.sha256(data).hexdigest() == HASHES[rel], f"corrupt embed: {{rel}}"
    p = pathlib.Path("/kaggle/working") / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(data)
_ITEMS = "{b64(items)}"
_i = zlib.decompress(base64.b64decode(_ITEMS)); assert hashlib.sha256(_i).hexdigest() == "{items_sha}", "corrupt embed"
EMB = json.loads(_i)
JOBS = EMB["jobs"]; REFS = {{int(k): v for k, v in EMB["refs"].items()}}; VZ_ITEMS = EMB["vizwiz_k18"]
sys.path.insert(0, "/kaggle/working/code")
from stress_images import degrade
from quality_v2 import edit as qedit
LAYERS = {LAYERS!r}; IMG_LAYERS = {IMG_LAYERS!r}
SHORT = {json.dumps(K19.SHORT)}
PROMPT_Q = {json.dumps(K19.PROMPT_Q)}
MAX_NEW_TOKENS = 8
OUT = "/kaggle/working/K20_outputs"; os.makedirs(OUT, exist_ok=True)
key = lambda j: f"{{j['split']}}|{{j['item']}}|{{j['version']}}"
print("EMBED_OK | jobs", len(JOBS), "| to generate", sum(j["a0"] is None for j in JOBS), "| VizWiz photos", len(VZ_ITEMS))
assert len(JOBS) == 273 * 7 + 272 + 545 * 7 and sum(j["a0"] is None for j in JOBS) == 819
"""),
        md("## 1. Qwen2.5-VL-7B-Instruct in fp16 over both GPUs (K16's loader and numerics guard)"),
        code(K19_MODEL_CELL),
        md("## 2. A-OKVQA validation (Part B, Part A) and train (fresh), checked against the stored questions"),
        code("""
from datasets import load_dataset
DS = {"partA": load_dataset("HuggingFaceM4/A-OKVQA", split="validation")}
DS["partB"] = DS["partA"]; DS["fresh"] = load_dataset("HuggingFaceM4/A-OKVQA", split="train")
bad = [key(j) for j in JOBS if DS[j["split"]][j["item"]]["question"] != j["question"]]
assert not bad, f"{len(bad)} questions differ from the dataset (first {bad[:3]}): STOP and report"
EDIT = {"blur": lambda im, i: degrade(im, "blur", i), "occlude": lambda im, i: degrade(im, "occlude", i),
        "lowlight": lambda im, i: degrade(im, "lowlight", i), "blur05": lambda im, i: qedit(im, "blur_05", i),
        "occ025": lambda im, i: qedit(im, "occ_025_rand", i), "dark060": lambda im, i: qedit(im, "dark_060_3", i)}
def picture(j):
    im = DS[j["split"]][j["item"]]["image"]
    return im if j["version"] == "clean" else EDIT[j["version"]](im, j["item"])
print("DATA_OK | all", len(JOBS), "questions match K06b, K09, K12 and K14")
"""),
        md("## 3. K19's feature passes (unchanged) and K06b's greedy answer"),
        code(K19_FEATURE_CELL + """
for j in [j for j in JOBS if j["a0"] is not None][:2] + [JOBS[-1]]:
    mt, h, g = features(picture(j), j["question"], j["a0"])
    print(f"  {key(j)}: a0 {j['a0']!r} | s1_tf {mt['s1_tf']:.3f} | ve {mt['ve']} | {mt['sec_photo']}s + {mt['sec_blank']}s")
    assert h.shape == (len(LAYERS), 3, HID) and g.shape == (len(IMG_LAYERS), HID)
print("SMOKE_OK")
"""),
        md("## 4. New answers for the three new-photo versions of the 273 test questions"),
        code("""
GF = f"{OUT}/gen_partB.jsonl"
prev = sorted(glob.glob("/kaggle/input/**/gen_partB.jsonl", recursive=True))
if prev and not os.path.exists(GF):
    import shutil; shutil.copy(prev[0], GF); print("RESUMED generations from", prev[0])
GEN = {}
if os.path.exists(GF):
    for l in open(GF):
        try: r = json.loads(l); GEN[r["key"]] = r
        except Exception: pass
todo = [j for j in JOBS if j["a0"] is None and key(j) not in GEN]
with open(GF, "a") as fh:
    for n, j in enumerate(todo, start=1):
        t = time.perf_counter()
        try:
            a0, tr = generate_a0(picture(j), j["question"])
        except FloatingPointError:
            a0, tr = None, None
        r = {"key": key(j), "item": j["item"], "version": j["version"], "a0": a0, "trunc": tr, "sec_gen": round(time.perf_counter() - t, 3)}
        fh.write(json.dumps(r) + "\\n"); GEN[r["key"]] = r
        if n % 100 == 0: fh.flush(); print(f"gen {n}/{len(todo)}", flush=True)
for j in JOBS:
    if j["a0"] is None:
        j["a0"] = GEN[key(j)]["a0"]
print("GEN_DONE", len(GEN), "| failed", sum(r["a0"] is None for r in GEN.values()))
"""),
        md("## 5. Feature passes for every question-version (test first), in shards of 400"),
        code("""
SHARD = 400
META = f"{OUT}/meta.jsonl"
prev = sorted(glob.glob("/kaggle/input/**/meta.jsonl", recursive=True), key=lambda f: -sum(1 for _ in open(f)))
if prev and not os.path.exists(META):
    import shutil; d = os.path.dirname(prev[0])
    for s in glob.glob(f"{d}/hid_*.npz"): shutil.copy(s, OUT)
    shards = {os.path.basename(s) for s in glob.glob(f"{OUT}/hid_*.npz")}
    open(META, "w").writelines([l for l in open(prev[0]) if l.strip() and json.loads(l)["shard"] in shards])
    print("RESUMED features from", prev[0])
done = set()
if os.path.exists(META):
    for l in open(META):
        try: done.add(json.loads(l)["key"])
        except Exception: pass
k = len(glob.glob(f"{OUT}/hid_*.npz")); rows, hs, gs = [], [], []
def flush():
    global k, rows, hs, gs
    if not rows: return
    name = f"hid_{k:03d}.npz"
    np.savez(f"{OUT}/{name}", keys=np.array([r["key"] for r in rows]), hid=np.stack(hs), img=np.stack(gs))
    with open(META, "a") as fh:
        for r in rows: fh.write(json.dumps({**r, "shard": name}) + "\\n")
    k += 1; rows, hs, gs = [], [], []
t1 = time.perf_counter()
for n, j in enumerate(JOBS, start=1):
    if key(j) in done: continue
    if (time.time() - T0) / 3600 > 11.0:
        print("TIME_GUARD: stopping; attach this output and run again"); break
    im = picture(j)
    if j["a0"] is None:
        mt, h, g = {"finite": False, "gen_failed": True}, np.zeros((len(LAYERS), 3, HID), np.float16), np.zeros((len(IMG_LAYERS), HID), np.float16)
    else:
        mt, h, g = features(im, j["question"], j["a0"])
        tq = time.perf_counter(); mt["q"] = answerability(im, j["question"]); mt["sec_q"] = round(time.perf_counter() - tq, 3)
    rows.append({"key": key(j), "split": j["split"], "item": j["item"], "version": j["version"], "a0": j["a0"], **mt}); hs.append(h); gs.append(g)
    if len(rows) >= SHARD: flush()
    if n % 200 == 0: print(f"ckpt {n}/{len(JOBS)}  {(time.perf_counter() - t1) / 60:.1f} min", flush=True)
flush()
meta = [json.loads(l) for l in open(META)]
print("FEATURES_DONE", len(meta), "of", len(JOBS), "| non-finite", sum(not m["finite"] for m in meta),
      "| test", sum(m["split"] == "partB" for m in meta), "of", 273 * 7)
assert sum(m["split"] == "partB" for m in meta) == 273 * 7, "test incomplete: attach this output and run again"
del model; gc.collect(); torch.cuda.empty_cache()
"""),
        md("## 6. LAVE labels for the 819 new answers (official code, Flan-T5-XL, K16's parsing)"),
        code(K19_LAVE_CLASS + """
JF = f"{OUT}/judge_partB_new.json"
prevj = sorted(glob.glob("/kaggle/input/**/judge_partB_new.json", recursive=True))
judged = {j["key"]: j for j in json.load(open(prevj[0]))} if prevj else {}
recs = [r for r in GEN.values() if r["a0"] is not None and r["key"] not in judged]
qtext = {j["item"]: j["question"] for j in JOBS if j["split"] == "partB"}
lave = LaveFT5Local()
scores, raws, b, s = {}, {}, 8, 0
order = sorted(range(len(recs)), key=lambda k: len(recs[k]["a0"]))
while s < len(order):
    idx = order[s:s + b]
    try:
        ids = lave.generate([lave.build_prompt(recs[k]["a0"], REFS[recs[k]["item"]], qtext[recs[k]["item"]]) for k in idx])
    except Exception as e:  # noqa: BLE001
        if ("out of memory" not in str(e).lower() and type(e).__name__ != "OutOfMemoryError") or b == 1:
            raise
        b = max(1, b // 2); torch.cuda.empty_cache(); print("OOM -> batch", b); continue
    pos = (ids == lave.tokenizer.eos_token_id).float().argmax(dim=1) - 1
    toks = ids[torch.arange(ids.size(0), device=ids.device), pos].tolist()
    last = [lave.tokenizer.decode([t], clean_up_tokenization_spaces=True).strip() for t in toks]
    for k_, r_ in zip(idx, last):
        scores[k_], raws[k_] = ((float(r_) - 1.0) / 2.0 if r_ in ("1", "2", "3") else 0.5), r_
    s += len(idx)
for k_, r in enumerate(recs):
    judged[r["key"]] = {"key": r["key"], "item": r["item"], "version": r["version"], "a0": r["a0"],
                        "score": scores[k_], "raw": raws[k_], "unexpected": raws[k_] not in ("1", "2", "3")}
json.dump(list(judged.values()), open(JF, "w"), indent=0)
print(f"JUDGE_DONE {len(judged)} | unexpected {sum(j['unexpected'] for j in judged.values())} | "
      f"mean score {np.mean([j['score'] for j in judged.values()]):.3f}")
del lave; gc.collect(); torch.cuda.empty_cache()
"""),
        md("## 7. Photos for the slides (JPEG, longer side 640): test questions x 7 versions, and the 544 VizWiz test photos"),
        code("""
from PIL import Image
PH = f"{OUT}/photos"; os.makedirs(f"{PH}/partB", exist_ok=True); os.makedirs(f"{PH}/vizwiz", exist_ok=True)
def save(im, path):
    im = im.convert("RGB"); w, h = im.size; m = max(w, h)
    if m > 640: im = im.resize((round(w * 640 / m), round(h * 640 / m)), Image.LANCZOS)
    im.save(path, quality=85)
for j in JOBS:
    if j["split"] == "partB":
        p = f"{PH}/partB/{j['item']}_{j['version']}.jpg"
        if not os.path.exists(p): save(picture(j), p)
_vw = load_dataset("lmms-lab/VizWiz-VQA", split="val")
for i in VZ_ITEMS:
    p = f"{PH}/vizwiz/{i}.jpg"
    if not os.path.exists(p): save(_vw[i]["image"], p)
print("PHOTOS_DONE", len(glob.glob(f"{PH}/partB/*.jpg")), "test photos |", len(glob.glob(f"{PH}/vizwiz/*.jpg")), "VizWiz photos")
"""),
        md("## 8. Save run facts"),
        code("""
meta_run = {"jobs": len(JOBS), "features": len(meta), "generated": len(GEN), "judged": len(judged),
            "minutes": round((time.time() - T0) / 60, 1), "transformers": transformers.__version__, "torch": torch.__version__,
            "sec_photo": float(np.median([m["sec_photo"] for m in meta if "sec_photo" in m])),
            "sec_blank": float(np.median([m["sec_blank"] for m in meta if "sec_blank" in m])),
            "sec_q": float(np.median([m["sec_q"] for m in meta if "sec_q" in m])),
            "sec_gen": float(np.median([r["sec_gen"] for r in GEN.values()]))}
json.dump(meta_run, open(f"{OUT}/k20_meta.json", "w"), indent=1); print(meta_run)
!du -sh /kaggle/working/K20_outputs
print("K20_COMPLETE" if len(meta) == len(JOBS) else "K20_PARTIAL: attach the output and run again to finish")
"""),
    ]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    OUT_NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    print("built", OUT_NB, "sha256", hashlib.sha256(OUT_NB.read_bytes()).hexdigest(), "| items sha256", items_sha[:16])


def _k19_cell(marker):
    nb = json.loads((ROOT / "notebooks/K19_self_diagnosis_kaggle.ipynb").read_text())
    for c in nb["cells"]:
        s = "".join(c["source"])
        if marker in s:
            return s
    raise KeyError(marker)


K19_MODEL_CELL = _k19_cell("class FiniteGuard")
_f = _k19_cell("def _msgs(image, question)")
K19_FEATURE_CELL = _f[: _f.index("for r in PART_A[:3]:")]
_l = _k19_cell("class LaveFT5Local")
K19_LAVE_CLASS = _l[: _l.index("JF = ")]

if __name__ == "__main__":
    build(*(Path(a) for a in sys.argv[1:3]))
