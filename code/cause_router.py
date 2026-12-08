"""A-pilot: cause-aware decision with "ask for a new photo", on saved data (exploratory).

Rules: docs/A_PILOT_PREDECLARATION.md (sha256 a3dc1550..., written 5 Nov 2026 before any of these numbers).

  python code/cause_router.py <out_dir>

Reads D02 (K06b + K07), K09 (blur, occlude, lowlight) and K11b features from the usual project paths.
Writes A_pilot_report.md and A_pilot_report.json.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import decision_policy as D  # noqa: E402
import innov_eval as E  # noqa: E402
import quality_v2 as Q  # noqa: E402
import run_decision as R  # noqa: E402
import stress_eval as S  # noqa: E402

ROOT = HERE.parent
K11B = ROOT / "results/innovation/K11b_quality.csv"
CONDS = ("clean", "blur", "occlude", "lowlight")
POLS = ("P0", "P2", "RA", "RC1", "RC2", "RO")


def decide(U, right, Uc, right_c, flagged, damaged, t):
    """Outcome per case (+1 right answer, -1 wrong answer, 0 abstain) and whether a retake was requested.

    U, right: score and label of the answer from the picture shown. Uc, right_c: the same for the clean picture
    (what a retake returns; for a clean case these equal U, right). flagged: detector says damaged. damaged: truth.
    """
    U, Uc = np.asarray(U, float), np.asarray(Uc, float)
    sh = np.where(right, 1, -1); cl = np.where(right_c, 1, -1)
    acc_sh, acc_cl = U <= t, Uc <= t
    p2 = np.where(acc_sh, sh, 0)
    after = np.where(acc_cl, cl, 0)                      # decision on the retake's answer
    none = np.zeros(len(U), bool)
    out = {"P0": (sh, none), "P2": (p2, none)}
    rq = ~acc_sh
    out["RA"] = (np.where(rq, after, p2), rq)
    rq = np.asarray(flagged, bool)
    out["RC1"] = (np.where(rq, after, p2), rq)
    rq = np.asarray(flagged, bool) & ~acc_sh
    out["RC2"] = (np.where(rq, after, p2), rq)
    rq = np.asarray(damaged, bool)
    out["RO"] = (np.where(rq, after, p2), rq)
    return {k: {"outcome": o.astype(int), "request": r} for k, (o, r) in out.items()}


def measures(o, rq):
    o = np.asarray(o); rq = np.asarray(rq, bool); n = len(o); ans = o != 0
    return {"n": n, "correct_per_100": 100 * float((o == 1).mean()), "coverage": float(ans.mean()),
            "risk": float((o == -1).sum() / ans.sum()) if ans.any() else None,
            "answered": int(ans.sum()), "wrong": int((o == -1).sum()),
            "requests_per_100": 100 * float(rq.mean()),
            "yield": float(((o == 1) & rq).sum() / rq.sum()) if rq.any() else None,
            "phi1": float(o.mean())}


def detector_calls(items_A, items_B):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    rows = list(csv.DictReader(open(K11B)))
    feat = {(int(r["item"]), r["tag"]): [float(r[k]) for k in Q.FEATURES] for r in rows}
    Xa = np.array([feat[(i, t)] for i in items_A for t in Q.TRAIN_TAGS])
    ya = [Q.EDITS[t][0] for i in items_A for t in Q.TRAIN_TAGS]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(Xa, ya)  # as innov_eval4.e8
    tags = {"clean": "clean", **Q.K09_TAG}
    return {c: clf.predict(np.array([feat[(i, tags[c])] for i in items_B])) for c in CONDS}


def load():
    clean = S.fit_clean(E.K06B, E.K07)
    d, Bt = clean["data"], clean["B"]
    A = D.split_ab(d.wrong.astype(int), D.SPLIT_SEED)[0]
    it = clean["items_B"]
    Uc, Rc = clean["U_B"], d.right_a0[Bt]
    shown = {"clean": (Uc, Rc)}
    for c in CONDS[1:]:
        s, ra, _, ex, items = R.load_d02(E.K09[c], E.K09[c], "lave")
        assert items == it and ex["question"] == clean["question"]
        shown[c] = (clean["model"].predict_proba(np.column_stack([s[k] for k in R.SIG4]).astype(float))[:, 1], ra)
    all_items = R.load_d02(E.K06B, E.K07, "lave")[4]
    det = detector_calls([all_items[j] for j in A], it)
    return clean, it, Uc, Rc, shown, det


def run(b=D.B):
    clean, it, Uc, Rc, shown, det = load()
    t = clean["t_answer"]; n = len(it)
    per = {}
    for c in CONDS:
        U, Rr = shown[c]
        per[c] = decide(U, Rr, Uc, Rc, det[c] != "clean", np.full(n, c != "clean"), t)
    idx = D._boot_idx(n, b)
    out = {"t": t, "n_questions": n, "flagged": {c: int((det[c] != "clean").sum()) for c in CONDS},
           "per_condition": {}, "pooled": {}, "tests": {}}
    for c in CONDS:
        out["per_condition"][c] = {p: measures(per[c][p]["outcome"], per[c][p]["request"]) for p in POLS}
        for p in POLS:
            m = out["per_condition"][c][p]
            if m["answered"]:
                out["per_condition"][c][p]["risk_wilson95"] = list(E3wilson(m["wrong"], m["answered"]))
    O = {p: np.stack([per[c][p]["outcome"] for c in CONDS], 1) for p in POLS}    # n x 4
    Q_ = {p: np.stack([per[c][p]["request"] for c in CONDS], 1) for p in POLS}
    for p in POLS:
        out["pooled"][p] = measures(O[p].ravel(), Q_[p].ravel())

    def boot(f):
        v = np.array([f(k) for k in idx]); return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    cp = lambda p, k: 100 * (O[p][k] == 1).mean()  # noqa: E731
    d1 = cp("RC1", slice(None)) - cp("P2", slice(None))
    ci1 = boot(lambda k: cp("RC1", k) - cp("P2", k))
    out["tests"]["A_H1"] = {"delta_correct_per_100": float(d1), "ci95": ci1,
                            "verdict": "supported" if ci1[0] > 0 else "directional" if d1 > 0 else "not supported"}
    risks = {c: out["per_condition"][c]["RC1"]["risk"] for c in CONDS}
    out["tests"]["A_H2"] = {"risk_by_condition": risks,
                            "wilson_upper": {c: out["per_condition"][c]["RC1"].get("risk_wilson95", [None, None])[1] for c in CONDS},
                            "verdict": "kept" if all(r is not None and r <= 0.20 + 1e-12 for r in risks.values()) else "not kept"}

    def yld(p, k):
        r = Q_[p][k]; return ((O[p][k] == 1) & r).sum() / max(r.sum(), 1)
    d3 = yld("RC1", slice(None)) - yld("RA", slice(None)); ci3 = boot(lambda k: yld("RC1", k) - yld("RA", k))
    out["tests"]["A_H3"] = {"yield_RC1": float(yld("RC1", slice(None))), "yield_RA": float(yld("RA", slice(None))),
                            "delta": float(d3), "ci95": ci3,
                            "verdict": ("cause targeting helps" if ci3[0] > 0 else "targeting hurts" if ci3[1] < 0 else "not shown")}
    gap = cp("RO", slice(None)) - cp("P2", slice(None))
    out["tests"]["A_H4"] = {"gap_closed": float(d1 / gap) if gap else None,
                            "clean_false_alarm_requests_per_100": out["per_condition"]["clean"]["RC1"]["requests_per_100"]}
    # descriptive: RC1 vs RA in correct per 100, and RC2 vs P2
    for a, bb in (("RC1", "RA"), ("RC2", "P2"), ("RO", "P2")):
        dd = cp(a, slice(None)) - cp(bb, slice(None))
        out["tests"][f"{a}_minus_{bb}"] = {"delta_correct_per_100": float(dd), "ci95": boot(lambda k: cp(a, k) - cp(bb, k))}
    return out


def E3wilson(k, n, z=1.96):
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(c - h), float(c + h)


NAMES = {"P0": "always answer", "P2": "accept or abstain (existing)", "RA": "retake whenever unsure (no cause)",
         "RC1": "cause-first retake (ours, primary)", "RC2": "cause + doubt retake (ours)", "RO": "perfect cause (upper bound)"}


def report(r):
    f = lambda x, nd=3: "—" if x is None else f"{x:.{nd}f}"  # noqa: E731
    L = ["# A-pilot: cause-aware decision with a retake request (exploratory; saved data)", "",
         "Rules: `docs/A_PILOT_PREDECLARATION.md` (sha256 a3dc1550…, written before these numbers). 273 Part B questions × "
         f"4 conditions = 1,092 cases. Cutoff t = {r['t']:.4f} (D02, Part A clean). Retake = the clean picture (optimistic).", "",
         "Detector flags (of 273): " + ", ".join(f"{c} {v}" for c, v in r["flagged"].items()), "",
         "## Pooled stream (each question once per condition)", "",
         "| Policy | correct per 100 | coverage | risk | requests per 100 | request yield | Φ₁ |", "|---|---|---|---|---|---|---|"]
    for p in POLS:
        m = r["pooled"][p]
        L.append(f"| {NAMES[p]} | {m['correct_per_100']:.1f} | {m['coverage']:.3f} | {f(m['risk'])} | {m['requests_per_100']:.1f} | "
                 f"{f(m['yield'])} | {m['phi1']:+.3f} |")
    L += ["", "## Per condition (correct per 100 / risk / requests per 100)", "",
          "| Policy | " + " | ".join(CONDS) + " |", "|---|" + "---|" * len(CONDS)]
    for p in POLS:
        cells = []
        for c in CONDS:
            m = r["per_condition"][c][p]
            cells.append(f"{m['correct_per_100']:.1f} / {f(m['risk'])} / {m['requests_per_100']:.0f}")
        L.append(f"| {NAMES[p]} | " + " | ".join(cells) + " |")
    t = r["tests"]
    L += ["", "## Pre-declared readings", "",
          f"- **A-H1** correct per 100, RC1 − P2: {t['A_H1']['delta_correct_per_100']:+.1f} "
          f"[{t['A_H1']['ci95'][0]:+.1f}, {t['A_H1']['ci95'][1]:+.1f}] → **{t['A_H1']['verdict']}**",
          "- **A-H2** RC1 risk by condition: " + ", ".join(
              f"{c} {f(v)} (Wilson top {f(t['A_H2']['wilson_upper'][c])})" for c, v in t["A_H2"]["risk_by_condition"].items())
          + f" → **{t['A_H2']['verdict']}**",
          f"- **A-H3** request yield RC1 {t['A_H3']['yield_RC1']:.3f} vs RA {t['A_H3']['yield_RA']:.3f}: "
          f"{t['A_H3']['delta']:+.3f} [{t['A_H3']['ci95'][0]:+.3f}, {t['A_H3']['ci95'][1]:+.3f}] → **{t['A_H3']['verdict']}**",
          f"- **A-H4** gap closed (RC1 − P2)/(RO − P2): {f(t['A_H4']['gap_closed'], 2)}; needless requests on clean pictures: "
          f"{t['A_H4']['clean_false_alarm_requests_per_100']:.1f} per 100",
          "", "Descriptive differences in correct per 100 (95% CI):"]
    for k in ("RC1_minus_RA", "RC2_minus_P2", "RO_minus_P2"):
        L.append(f"- {k}: {t[k]['delta_correct_per_100']:+.1f} [{t[k]['ci95'][0]:+.1f}, {t[k]['ci95'][1]:+.1f}]")
    return "\n".join(L) + "\n"


def main(argv):
    out = Path(argv[1]); out.mkdir(parents=True, exist_ok=True)
    r = run()
    (out / "A_pilot_report.json").write_text(json.dumps(r, indent=1))
    (out / "A_pilot_report.md").write_text(report(r))
    print(report(r)); print("A_PILOT_OK")


if __name__ == "__main__":
    main(sys.argv)
