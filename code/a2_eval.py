"""A2: the A-pilot rerun with the stricter detector D2 (exploratory; rules in docs/A2_DETECTOR_PREDECLARATION.md).

  python code/a2_eval.py <out_dir>

Writes A2_report.{md,json} and results/innovation/frozen_detector_v2.json (D2, frozen for K14).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cause_router as CR  # noqa: E402
import decision_policy as D  # noqa: E402
import detector_v2 as V  # noqa: E402
import quality_v2 as Q  # noqa: E402
import run_decision as R  # noqa: E402
import innov_eval as E  # noqa: E402

FROZEN = HERE.parent / "results/innovation/frozen_detector_v2.json"


def features_table():
    rows = list(csv.DictReader(open(CR.K11B)))
    return {(int(r["item"]), r["tag"]): [float(r[k]) for k in Q.FEATURES] for r in rows}


def train_d2(items_A, feat):
    X = [feat[(i, t)] for i in items_A for t in Q.TRAIN_TAGS]
    y = [int(Q.EDITS[t][0] != "clean") for i in items_A for t in Q.TRAIN_TAGS]
    g = [i for i in items_A for _ in Q.TRAIN_TAGS]
    return V.fit_d2(X, y, g)


def run(b=D.B):
    clean, it, Uc, Rc, shown, det1 = CR.load()
    t = clean["t_answer"]; n = len(it)
    all_items = R.load_d02(E.K06B, E.K07, "lave")[4]
    A = D.split_ab(clean["data"].wrong.astype(int), D.SPLIT_SEED)[0]
    feat = features_table()
    fz = train_d2([all_items[j] for j in A], feat)
    tags = {"clean": "clean", **Q.K09_TAG}
    det2 = {c: V.flags(fz, np.array([feat[(i, tags[c])] for i in it])) for c in CR.CONDS}
    out = {"t": t, "n_questions": n, "detector_v2": fz,
           "flags_D1": {c: int((det1[c] != "clean").sum()) for c in CR.CONDS},
           "flags_D2": {c: int(det2[c].sum()) for c in CR.CONDS},
           "D2_flag_rate_by_test_tag": {tg: float(V.flags(fz, np.array([feat[(i, tg)] for i in it])).mean())
                                        for tg in Q.TEST_TAGS},
           "per_condition": {}, "pooled": {}, "requests": {}, "tests": {}}
    per = {}
    for c in CR.CONDS:
        U, Rr = shown[c]
        dmg = np.full(n, c != "clean")
        d1 = CR.decide(U, Rr, Uc, Rc, det1[c] != "clean", dmg, t)
        d2 = CR.decide(U, Rr, Uc, Rc, det2[c], dmg, t)
        per[c] = {"P2": d1["P2"], "RA": d1["RA"], "RC1": d1["RC1"], "RC1_D2": d2["RC1"], "RO": d1["RO"]}
    pols = list(per["clean"])
    for c in CR.CONDS:
        out["per_condition"][c] = {}
        for p in pols:
            m = CR.measures(per[c][p]["outcome"], per[c][p]["request"])
            if m["answered"]:
                m["risk_wilson95"] = list(CR.E3wilson(m["wrong"], m["answered"]))
            out["per_condition"][c][p] = m
    O = {p: np.stack([per[c][p]["outcome"] for c in CR.CONDS], 1) for p in pols}
    Rq = {p: np.stack([per[c][p]["request"] for c in CR.CONDS], 1) for p in pols}
    for p in pols:
        out["pooled"][p] = CR.measures(O[p].ravel(), Rq[p].ravel())
        if p != "P2":
            out["requests"][p] = V.request_counts(O[p].ravel(), Rq[p].ravel(), O["P2"].ravel())
    idx = D._boot_idx(n, b)
    cp = lambda p, k: 100 * (O[p][k] == 1).mean()  # noqa: E731

    def diff(a, bb):
        v = np.array([cp(a, k) - cp(bb, k) for k in idx])
        return {"delta": float(cp(a, slice(None)) - cp(bb, slice(None))),
                "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}

    for a, bb in (("RC1_D2", "P2"), ("RC1_D2", "RC1"), ("RC1", "P2")):
        out["tests"][f"{a}_minus_{bb}"] = diff(a, bb)
    needless = out["per_condition"]["clean"]["RC1_D2"]["requests_per_100"]
    risks = {c: out["per_condition"][c]["RC1_D2"]["risk"] for c in CR.CONDS}
    h3 = out["tests"]["RC1_D2_minus_RC1"]
    out["tests"]["A2_H1"] = {"needless_per_100_clean": needless, "verdict": "cut" if needless <= 15 else "not cut"}
    out["tests"]["A2_H2"] = {"risk_by_condition": risks,
                             "verdict": "kept" if all(r is not None and r <= 0.20 + 1e-12 for r in risks.values()) else "broken"}
    out["tests"]["A2_H3"] = {**h3, "verdict": "no material loss" if h3["ci95"][0] > -2.0 else "loss"}
    out["overall"] = ("D2 is the better detector"
                      if (out["tests"]["A2_H1"]["verdict"], out["tests"]["A2_H2"]["verdict"], out["tests"]["A2_H3"]["verdict"])
                      == ("cut", "kept", "no material loss") else "D2 not shown better")
    return out


NAMES = {"P2": "accept or abstain", "RA": "retake whenever unsure", "RC1": "cause-first, pilot detector D1",
         "RC1_D2": "cause-first, stricter detector D2", "RO": "perfect cause (bound)"}


def report(r):
    f = lambda x: "—" if x is None else f"{x:.3f}"  # noqa: E731
    fz = r["detector_v2"]
    L = ["# A2: cause-first retake with a stricter damage detector (exploratory; saved data)", "",
         "Rules: `docs/A2_DETECTOR_PREDECLARATION.md` (written before these numbers). Part B, 273 questions × 4 conditions; "
         "retake = clean picture (optimistic, as in the pilot).", "",
         f"D2 threshold τ = {fz['tau']:.3f} (out-of-fold on Part A: clean flagged {fz['oof_clean_flag_rate']:.3f}, "
         f"damaged flagged {fz['oof_damaged_flag_rate']:.3f}).", "",
         "| Flags (of 273) | " + " | ".join(CR.CONDS) + " |", "|---|" + "---|" * 4,
         "| D1 (pilot) | " + " | ".join(str(r["flags_D1"][c]) for c in CR.CONDS) + " |",
         "| D2 (stricter) | " + " | ".join(str(r["flags_D2"][c]) for c in CR.CONDS) + " |", "",
         "## Pooled stream", "",
         "| Policy | right per 100 | coverage | risk | requests per 100 | useful | harmful | neutral | useful per request |",
         "|---|---|---|---|---|---|---|---|---|"]
    for p, m in r["pooled"].items():
        q = r["requests"].get(p, {"useful": 0, "harmful": 0, "neutral": 0, "useful_per_request": None})
        L.append(f"| {NAMES[p]} | {m['correct_per_100']:.1f} | {m['coverage']:.3f} | {f(m['risk'])} | {m['requests_per_100']:.1f} | "
                 f"{q['useful']} | {q['harmful']} | {q['neutral']} | {f(q['useful_per_request'])} |")
    L += ["", "## Per condition (right per 100 / risk [Wilson top] / requests per 100)", "",
          "| Policy | " + " | ".join(CR.CONDS) + " |", "|---|" + "---|" * 4]
    for p in r["pooled"]:
        cells = []
        for c in CR.CONDS:
            m = r["per_condition"][c][p]
            top = m.get("risk_wilson95", [None, None])[1]
            cells.append(f"{m['correct_per_100']:.1f} / {f(m['risk'])} [{f(top)}] / {m['requests_per_100']:.0f}")
        L.append(f"| {NAMES[p]} | " + " | ".join(cells) + " |")
    t = r["tests"]
    L += ["", "D2 flag rate on held-out edits (Part B): " +
          ", ".join(f"{k} {v:.2f}" for k, v in r["D2_flag_rate_by_test_tag"].items()), "",
          "## Pre-declared readings", "",
          f"- **A2-H1** needless requests per 100 clean pictures: {t['A2_H1']['needless_per_100_clean']:.1f} → **{t['A2_H1']['verdict']}**",
          "- **A2-H2** RC1-D2 risk: " + ", ".join(f"{c} {f(v)}" for c, v in t["A2_H2"]["risk_by_condition"].items())
          + f" → **{t['A2_H2']['verdict']}**",
          f"- **A2-H3** RC1-D2 − RC1, right per 100: {t['A2_H3']['delta']:+.1f} [{t['A2_H3']['ci95'][0]:+.1f}, "
          f"{t['A2_H3']['ci95'][1]:+.1f}] → **{t['A2_H3']['verdict']}**",
          f"- **Overall:** {r['overall']}", "",
          "Also: RC1-D2 − accept-or-abstain " + f"{t['RC1_D2_minus_P2']['delta']:+.1f} [{t['RC1_D2_minus_P2']['ci95'][0]:+.1f}, "
          f"{t['RC1_D2_minus_P2']['ci95'][1]:+.1f}]; RC1 − accept-or-abstain {t['RC1_minus_P2']['delta']:+.1f} "
          f"[{t['RC1_minus_P2']['ci95'][0]:+.1f}, {t['RC1_minus_P2']['ci95'][1]:+.1f}] (right answers per 100)."]
    return "\n".join(L) + "\n"


def main(argv):
    od = Path(argv[1]); od.mkdir(parents=True, exist_ok=True)
    r = run()
    V.save(r["detector_v2"], FROZEN)
    (od / "A2_report.json").write_text(json.dumps(r, indent=1))
    (od / "A2_report.md").write_text(report(r))
    print(report(r)); print("A2_OK")


if __name__ == "__main__":
    main(sys.argv)
