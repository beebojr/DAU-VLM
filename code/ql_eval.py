"""QL: do the frozen damage detectors D1 and D2 agree with human quality labels on real VizWiz photos?

Rules: docs/QL_VIZWIZ_QUALITY_PREDECLARATION.md (written before the labels were downloaded or opened).

  python code/ql_eval.py LABELS_DIR OUT_DIR

LABELS_DIR holds VizWiz-QualityIssues annotation JSON files (Chiu, Zhao and Gurari, CVPR 2020; any *.json under it,
each a list of {"image", "flaws": {BLR, BRT, DRK, FRM, NON, OBS, OTH, ROT}, "unrecognizable"}). Nothing is fitted:
D1 (results/innovation/frozen_detector.json) and D2 (frozen_detector_v2.json) are applied as frozen to the picture
features already saved by K16, K17 and K18 (k16_quality.csv: the photo exactly as the model saw it).
"""
from __future__ import annotations

import csv
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
import detector_v2 as D2  # noqa: E402
import freeze_detector as FD  # noqa: E402

INNOV = ROOT / "results" / "innovation"
RUNS = ["K16", "K17", "K18"]
FEATURES = ["log_lap_var", "mean_grey", "std_grey", "sharp_per_contrast", "flat_block_share"]
VOTE = 2                      # a flaw counts if at least 2 of 5 workers chose it (Chiu et al. 2020)
IN_SCOPE = {"BLR": "blur", "DRK": "lowlight", "OBS": "occlude"}   # the three damage types the detectors were built for
ALL_FLAWS = ["BLR", "BRT", "DRK", "FRM", "OBS", "OTH", "ROT"]
B, SEED = 10_000, 20261018
MIN_MATCH = 0.90              # stop if fewer than 90% of our photos are found in the labels
MIN_SANITY_AUC = 0.60         # name check: unrecognizable votes must rank VizWiz-VQA "unanswerable" photos higher


def load_photos(innov=INNOV, runs=RUNS):
    rows = {}
    for r in runs:
        lab = {x["item"]: x for x in csv.DictReader(open(innov / r / "k16_labels.csv"))}
        for x in csv.DictReader(open(innov / r / "k16_quality.csv")):
            if x["tag"] != "shown":
                continue
            l = lab[x["item"]]
            qid = l["question_id"]
            assert qid not in rows, f"photo in two runs: {qid}"
            rows[qid] = {"run": r, "qid": qid, "category": l["category"], "n_unans": int(l["n_unanswerable"]),
                         "x": [float(x[k]) for k in FEATURES]}
    return rows


def load_labels(labels_dir):
    out = {}
    for f in sorted(glob.glob(str(Path(labels_dir) / "**" / "*.json"), recursive=True)):
        data = json.load(open(f))
        if not isinstance(data, list):
            continue
        for d in data:
            if isinstance(d, dict) and "image" in d and "flaws" in d:
                out[Path(d["image"]).stem] = {"flaws": {k: int(v) for k, v in d["flaws"].items()},
                                             "unrec": int(d.get("unrecognizable", 0)), "file": Path(f).name}
    return out


def auc(score, y):
    """Mann-Whitney AUC with ties counted half; None if a class is empty."""
    s, y = np.asarray(score, float), np.asarray(y, bool)
    p, n = s[y], s[~y]
    if len(p) == 0 or len(n) == 0:
        return None
    order = np.argsort(np.concatenate([p, n]), kind="mergesort")
    allv = np.concatenate([p, n])[order]
    ranks = np.empty(len(allv)); i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1; i = j + 1
    r = np.empty(len(allv)); r[order] = ranks
    return float((r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))


def wilson(k, n, z=1.959964):
    if n == 0:
        return [None, None]
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def rate(flag, mask):
    k, n = int(np.sum(flag & mask)), int(np.sum(mask))
    return {"flagged": k, "n": n, "rate": k / n if n else None, "wilson95": wilson(k, n)}


def boot_auc(score, y, rng, b=B):
    s, y = np.asarray(score, float), np.asarray(y, bool); n = len(s); out = []
    for _ in range(b):
        i = rng.integers(0, n, n)
        a = auc(s[i], y[i])
        if a is not None:
            out.append(a)
    return [float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))]


def d1_scores(X):
    fz = json.load(open(INNOV / "frozen_detector.json"))
    z = (np.asarray(X, float) - np.array(fz["mean"])) / np.array(fz["scale"])
    logit = z @ np.array(fz["coef"]).T + np.array(fz["intercept"])
    p = np.exp(logit - logit.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    cls = np.array(fz["classes"])
    pred = cls[np.argmax(logit, 1)]
    assert (pred == FD.predict(fz, X)).all()
    return 1 - p[:, list(cls).index("clean")], pred != "clean", pred


def d2_scores(X):
    fz = json.load(open(INNOV / "frozen_detector_v2.json"))
    return D2.p_damaged(fz, X), D2.flags(fz, X)


def evaluate(photos, labels, seed=SEED, b=B):
    qids = sorted(photos)
    found = [q for q in qids if q in labels]
    rep = {"photos": len(qids), "found_in_labels": len(found), "match_share": len(found) / len(qids),
           "label_files": sorted({labels[q]["file"] for q in found})}
    unans = np.array([photos[q]["category"] == "unanswerable" for q in found])
    unrec = np.array([labels[q]["unrec"] for q in found])
    rep["sanity_auc_unrec_vs_unanswerable"] = auc(unrec, unans)
    rep["stop"] = None
    if rep["match_share"] < MIN_MATCH:
        rep["stop"] = f"only {len(found)} of {len(qids)} photos found in the labels (< {MIN_MATCH:.0%})"
    elif rep["sanity_auc_unrec_vs_unanswerable"] is None or rep["sanity_auc_unrec_vs_unanswerable"] < MIN_SANITY_AUC:
        rep["stop"] = "names do not line up: unrecognizable votes do not track VizWiz-VQA 'unanswerable'"
    if rep["stop"]:
        return rep

    X = np.array([photos[q]["x"] for q in found])
    fl = {k: np.array([labels[q]["flaws"].get(k, 0) >= VOTE for q in found]) for k in ALL_FLAWS}
    in_scope = fl["BLR"] | fl["DRK"] | fl["OBS"]
    clear = ~np.any(np.stack([fl[k] for k in ALL_FLAWS]), 0) & (unrec <= 1)
    rep["counts"] = {"in_scope_damaged": int(in_scope.sum()), "clear": int(clear.sum()),
                     **{f"{k}>=2": int(fl[k].sum()) for k in ALL_FLAWS}, "unrecognizable>=3": int((unrec >= 3).sum())}

    s1, f1, pred1 = d1_scores(X)
    s2, f2 = d2_scores(X)
    rng = np.random.default_rng(seed)
    both = in_scope | clear
    for name, s, f in [("D1", s1, f1), ("D2", s2, f2)]:
        r = {"flag_rate_all": rate(f, np.ones(len(f), bool)),
             "false_alarm_on_clear": rate(f, clear),
             "hit_on_in_scope_damaged": rate(f, in_scope),
             **{f"hit_on_{k}": rate(f, fl[k]) for k in ALL_FLAWS},
             "hit_on_unrecognizable>=3": rate(f, unrec >= 3),
             "auc_in_scope_vs_clear": auc(s[both], in_scope[both]),
             "auc_ci95": boot_auc(s[both], in_scope[both], rng, b),
             "auc_blur_vs_clear": auc(s[fl["BLR"] | clear], fl["BLR"][fl["BLR"] | clear])}
        rep[name] = r
    # D1's predicted damage type against the human flaw (descriptive)
    rep["D1_type_match"] = {c: {"predicted": int((pred1 == c).sum()),
                                "human_flaw_present": int(((pred1 == c) & fl[k]).sum())}
                            for k, c in IN_SCOPE.items()}
    rep["readings"] = readings(rep)
    return rep


def readings(rep):
    d1, d2 = rep["D1"], rep["D2"]
    h1 = "signal" if d1["auc_ci95"][0] > 0.5 else "no signal"
    h1b = "signal" if d2["auc_ci95"][0] > 0.5 else "no signal"
    fa = d2["false_alarm_on_clear"]["rate"]
    h2 = "holds" if fa is not None and fa <= 0.20 else "does not hold"
    hit = d2["hit_on_BLR"]["rate"]
    h3 = "met" if hit is not None and hit >= 0.50 else "not met"
    return {"QL-H1 D1 ranks damaged above clear": h1, "QL-H1b D2 ranks damaged above clear": h1b,
            "QL-H2 D2 false alarms on clear <= 0.20": h2, "QL-H3 D2 catches >= 50% of human-labelled blur": h3,
            "overall": "D2 transfers to real photos" if (h2 == "holds" and h3 == "met") else "D2 does not transfer"}


def write_md(rep, path):
    L = ["# QL: frozen damage detectors vs VizWiz human quality labels", "",
         "Rules: `docs/QL_VIZWIZ_QUALITY_PREDECLARATION.md`. Nothing fitted. Rates with Wilson 95%; AUC with bootstrap 95% (B = 10,000).", "",
         f"Photos: {rep['photos']}; found in the labels: {rep['found_in_labels']} ({rep['match_share']:.1%}). "
         f"Name check AUC (unrecognizable votes vs VizWiz-VQA 'unanswerable'): {rep['sanity_auc_unrec_vs_unanswerable']}."]
    if rep["stop"]:
        L += ["", f"**STOPPED:** {rep['stop']}"]
    else:
        L += ["", f"Counts: {rep['counts']}", "", "| | D1 | D2 |", "|---|---|---|"]
        f = lambda r: f"{r['flagged']}/{r['n']} = {r['rate']:.3f} [{r['wilson95'][0]:.3f}, {r['wilson95'][1]:.3f}]" if r["n"] else "n = 0"
        for k in ["flag_rate_all", "false_alarm_on_clear", "hit_on_in_scope_damaged", "hit_on_BLR", "hit_on_DRK",
                  "hit_on_OBS", "hit_on_FRM", "hit_on_ROT", "hit_on_BRT", "hit_on_unrecognizable>=3"]:
            L.append(f"| {k} | {f(rep['D1'][k])} | {f(rep['D2'][k])} |")
        for d in ["D1", "D2"]:
            L.append(f"\n{d} AUC (in-scope damaged vs clear): {rep[d]['auc_in_scope_vs_clear']:.3f} "
                     f"[{rep[d]['auc_ci95'][0]:.3f}, {rep[d]['auc_ci95'][1]:.3f}]; blur vs clear {rep[d]['auc_blur_vs_clear']:.3f}")
        L += ["", f"D1 type match (descriptive): {rep['D1_type_match']}", "", "## Readings (as pre-declared)"]
        L += [f"- {k}: **{v}**" for k, v in rep["readings"].items()]
    Path(path).write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    rep = evaluate(load_photos(), load_labels(sys.argv[1]))
    (out / "QL_report.json").write_text(json.dumps(rep, indent=2))
    write_md(rep, out / "QL_report.md")
    print("QL_STOP" if rep["stop"] else "QL_OK", json.dumps(rep.get("readings", rep["stop"])))
