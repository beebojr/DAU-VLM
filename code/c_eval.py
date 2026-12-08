"""Proposal C: ask for a new photo only when it is worth it (docs/C_VOI_PREDECLARATION.md).

  python code/c_eval.py <out_dir> <K15_outputs> <K12_outputs> <K14_runs_root>

Fits VOI (and the ablation VOI-noQ) once on the 273 Part B validation questions x 4 conditions (retake = the clean
picture), freezes them to results/innovation/frozen_voi.json, then scores every policy on the 545 fresh questions x 4
conditions with K14's imperfect retakes. Nothing is fitted on the test set.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import decision_policy as D  # noqa: E402
import detector_v2 as V  # noqa: E402
import freeze_detector as FD  # noqa: E402
import innov_eval as E  # noqa: E402
import innov_eval3 as E3  # noqa: E402
import innov_eval4 as E4  # noqa: E402
import k14_eval as K  # noqa: E402
import quality_v2 as Q  # noqa: E402
import run_decision as R  # noqa: E402

ROOT = HERE.parent
CONDS = ("clean", "blur", "occlude", "lowlight")
SIG = ("s1_wordconf", "s2_selfcheck", "s3_se_clean", "s4_vse_noisy")
FEATS_NOQ = ("U", *SIG, *Q.FEATURES)
FEATS = (*FEATS_NOQ, "q")
C_PRIMARY, C_GRID = 0.10, (0.0, 0.05, 0.10, 0.20, 0.30, 0.50)
ALPHA, RCQ_T, H2_MARGIN = 1.0, 0.5, 0.03
POLS = ("P0", "P2", "RA", "RC1", "RC1_D2", "RO", "VOI", "VOI_noQ", "RCQ", "ORACLE")
FROZEN = ROOT / "results/innovation/frozen_voi.json"
K11B = ROOT / "results/innovation/K11b_quality.csv"
PARTB = ROOT / "results/stress/partB_items.json"


# ----------------------------------------------------------------------------- core (pure functions; tested)
def score(right):
    return np.where(np.asarray(right, bool), 1, -1)


def p2_after(U, right, Ur, right_r, t):
    """Outcome of accept-or-abstain on the picture shown, and of the same rule on the retake."""
    p2 = np.where(np.asarray(U) <= t, score(right), 0)
    after = np.where(np.asarray(Ur) <= t, score(right_r), 0)
    return p2, after


def fit_ridge(X, g, alpha=ALPHA):
    X = np.asarray(X, float); g = np.asarray(g, float)
    mu, sd = X.mean(0), X.std(0); sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    A = Z.T @ Z + alpha * np.eye(Z.shape[1])
    b0 = g.mean(); w = np.linalg.solve(A, Z.T @ (g - b0))
    return {"mean": mu.tolist(), "scale": sd.tolist(), "coef": w.tolist(), "intercept": float(b0)}


def predict(m, X):
    Z = (np.asarray(X, float) - np.array(m["mean"])) / np.array(m["scale"])
    return Z @ np.array(m["coef"]) + m["intercept"]


def policies(case, t, ghat, ghat_noq, c):
    """Outcome (+1/-1/0) and request flag per case for every policy. case: dict of arrays over one condition."""
    p2, after = p2_after(case["U"], case["right"], case["Ur"], case["right_r"], t)
    sh = score(case["right"]); n = len(p2)
    asks = {"P0": None, "P2": np.zeros(n, bool), "RA": np.asarray(case["U"]) > t, "RC1": case["f1"],
            "RC1_D2": case["f2"], "RO": case["damaged"], "VOI": ghat > c, "VOI_noQ": ghat_noq > c,
            "RCQ": np.asarray(case["f1"], bool) & (np.asarray(case["q"]) < RCQ_T), "ORACLE": (after - p2) > 0}
    out = {}
    for p, a in asks.items():
        if a is None:
            out[p] = (sh, np.zeros(n, bool))
        else:
            a = np.asarray(a, bool); out[p] = (np.where(a, after, p2), a)
    return out


def utility(o, r, c):
    return 100 * float(np.mean(np.asarray(o) - c * np.asarray(r, float)))


def auroc(score_, label):
    s = np.asarray(score_, float); y = np.asarray(label, bool)
    if y.all() or not y.any():
        return None
    from scipy.stats import rankdata
    rk = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return float((rk[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def evaluate(test, t, mv, mn, b=D.B):
    """test: {cond: case}; every case has the same questions in the same order."""
    n = len(test["clean"]["U"])
    gv = {c: predict(mv, test[c]["X"]) for c in CONDS}
    gn = {c: predict(mn, test[c]["Xn"]) for c in CONDS}

    def run(c_cost):
        per = {c: policies(test[c], t, gv[c], gn[c], c_cost) for c in CONDS}
        O = {p: np.stack([per[c][p][0] for c in CONDS], 1) for p in POLS}
        Rq = {p: np.stack([per[c][p][1] for c in CONDS], 1) for p in POLS}
        return per, O, Rq

    per, O, Rq = run(C_PRIMARY)
    idx = D._boot_idx(n, b)
    U_ = lambda p, k, c=C_PRIMARY, O=O, Rq=Rq: utility(O[p][k], Rq[p][k], c)  # noqa: E731

    def risk(p, k):
        o = O[p][k].ravel(); a = o != 0
        return float((o[a] == -1).mean()) if a.any() else np.nan

    def boot(f):
        v = np.array([f(k) for k in idx]); v = v[~np.isnan(v)]
        return v, [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    full = slice(None); T = {}
    for h, (a, bb) in (("C-H1", ("VOI", "RC1")), ("C-H3", ("VOI", "VOI_noQ"))):
        d = U_(a, full) - U_(bb, full); v, ci = boot(lambda k: U_(a, k) - U_(bb, k))
        T[h] = {"delta_utility_per_100": d, "ci95": ci, "p_one_sided": float((v <= 0).mean()),
                "verdict": "supported" if ci[0] > 0 else "directional" if d > 0 else "not supported"}
    d2 = risk("VOI", full) - risk("RC1", full); _, ci2 = boot(lambda k: risk("VOI", k) - risk("RC1", k))
    T["C-H2"] = {"risk_VOI": risk("VOI", full), "risk_RC1": risk("RC1", full), "delta": d2, "ci95": ci2,
                 "verdict": "kept" if ci2[1] < H2_MARGIN else "kept (point only)" if d2 < H2_MARGIN else "broken"}
    T["holm"] = K.holm({"C-H1": T["C-H1"]["p_one_sided"], "C-H3": T["C-H3"]["p_one_sided"]})
    h1, h2, h3 = T["C-H1"]["verdict"], T["C-H2"]["verdict"], T["C-H3"]["verdict"]
    if h1 == "supported" and h2.startswith("kept"):
        overall = ("asking only when it is worth it beats asking whenever the picture looks damaged"
                   + ("; the answerability signal adds value" if h3 == "supported"
                      else "; the gain comes from the cost-aware rule, not from the answerability signal"))
    else:
        overall = "not shown: RC1 stays the recommended rule"
    for a, bb in (("VOI", "RC1_D2"), ("VOI", "RA"), ("RCQ", "RC1"), ("VOI_noQ", "RC1"), ("ORACLE", "RC1")):
        d = U_(a, full) - U_(bb, full); _, ci = boot(lambda k: U_(a, k) - U_(bb, k))
        T[f"{a}_minus_{bb}"] = {"delta_utility_per_100": d, "ci95": ci}
    rp = lambda p: 100 * float((O[p] == 1).mean())  # noqa: E731
    _, ci = boot(lambda k: 100 * float((O["VOI"][k] == 1).mean() - (O["RC1"][k] == 1).mean()))
    T["right_per_100_VOI_minus_RC1"] = {"delta": rp("VOI") - rp("RC1"), "ci95": ci}

    def table(O, Rq, c_cost):
        rows = {}
        for p in POLS:
            o, r = O[p].ravel(), Rq[p].ravel(); a = o != 0
            rows[p] = {"utility_per_100": utility(o, r, c_cost), "right_per_100": 100 * float((o == 1).mean()),
                       "coverage": float(a.mean()), "risk": float((o[a] == -1).mean()) if a.any() else None,
                       "requests_per_100": 100 * float(r.mean()),
                       "needless_per_100_clean": 100 * float(Rq[p][:, 0].mean()),
                       **(V.request_counts(o, r, O["P2"].ravel()) if p != "P2" else {})}
            rows[p]["useful_per_request"] = (rows[p]["useful"] / r.sum()) if r.sum() and "useful" in rows[p] else None
        return rows

    res = {"n_questions": n, "conditions": list(CONDS), "c_primary": C_PRIMARY, "tests": T, "overall": overall,
           "pooled": table(O, Rq, C_PRIMARY),
           "per_condition": {c: {p: {"right_per_100": 100 * float((per[c][p][0] == 1).mean()),
                                     "risk": (float((per[c][p][0] == -1).sum() / (per[c][p][0] != 0).sum())
                                              if (per[c][p][0] != 0).any() else None),
                                     "requests_per_100": 100 * float(per[c][p][1].mean()),
                                     "utility_per_100": utility(per[c][p][0], per[c][p][1], C_PRIMARY)}
                                 for p in POLS} for c in CONDS},
           "c_curve": {}}
    for cc in C_GRID:
        _, O2, R2 = run(cc)
        res["c_curve"][str(cc)] = {p: utility(O2[p], R2[p], cc) for p in POLS}
    dmg = np.concatenate([test[c]["damaged"] for c in CONDS])
    qq = np.concatenate([test[c]["q"] for c in CONDS])
    def _gain(c):
        p2, after = p2_after(test[c]["U"], test[c]["right"], test[c]["Ur"], test[c]["right_r"], t)
        return after - p2
    useful = np.concatenate([_gain(c) > 0 for c in CONDS])
    res["signal"] = {"auroc_1mq_damaged": auroc(1 - qq, dmg), "auroc_1mq_retake_useful": auroc(1 - qq, useful),
                     "mean_q": {c: float(np.mean(test[c]["q"])) for c in CONDS},
                     "q_missing": int(sum(test[c].get("q_missing", 0) for c in CONDS))}
    return res


# ----------------------------------------------------------------------------- loading
def q_table(path):
    out = {}
    for r in csv.DictReader(open(path)):
        v = r["q"]; out[(r["split"], int(r["item"]), r["cond"])] = float(v) if v not in ("", "None") else None
    return out


def _q(qt, split, items, cond):
    v = [qt.get((split, i, cond)) for i in items]
    assert all((split, i, cond) in qt for i in items), f"K15 rows missing for {split}/{cond}"
    miss = sum(x is None for x in v)
    return np.array([0.5 if x is None else x for x in v], float), miss


def _sig(d1, d2):
    s, ra, _, ex, items = R.load_d02(d1, d2, "lave")
    fz = E4.frozen()
    U = E3.apply_lr(fz["U"], np.column_stack([s[k] for k in fz["signals_full"]]).astype(float))
    return {k: np.asarray(s[k], float) for k in SIG}, U, np.asarray(ra, bool), list(items)


def _X(sig, U, qual, q):
    base = np.column_stack([U, *[sig[k] for k in SIG], qual])
    return np.column_stack([base, q]), base


def train_set(qt):
    fz = E4.frozen(); t = fz["t_answer"]
    pb = json.loads(PARTB.read_text())
    sc, Uc, rc, it = _sig(E.K06B, E.K07)
    pos = [it.index(i) for i in pb]
    sc = {k: v[pos] for k, v in sc.items()}; Uc, rc = Uc[pos], rc[pos]
    feat = {(int(r["item"]), r["tag"]): [float(r[k]) for k in Q.FEATURES] for r in csv.DictReader(open(K11B))}
    tags = {"clean": "clean", **Q.K09_TAG}
    Xs, Xns, gs, miss = [], [], [], 0
    for c in CONDS:
        if c == "clean":
            s, U, r = sc, Uc, rc
        else:
            s, U, r, it9 = _sig(E.K09[c], E.K09[c]); assert it9 == pb, f"K09 {c}: items differ from Part B"
        qual = np.array([feat[(i, tags[c])] for i in pb])
        q, m = _q(qt, "val_partB", pb, c); miss += m
        X, Xn = _X(s, U, qual, q)
        p2, after = p2_after(U, r, Uc, rc, t)                     # training retake = the clean picture
        Xs.append(X); Xns.append(Xn); gs.append(after - p2)
    return np.vstack(Xs), np.vstack(Xns), np.concatenate(gs), miss


def test_set(qt, k12_dir, root):
    root = Path(root)
    d1 = json.loads(K.D1_PATH.read_text()); d2 = json.loads(K.D2_PATH.read_text())
    sc, Uc, rc, items = _sig(k12_dir, k12_dir)
    qual_c = K._quality(root / "K14_blur_outputs")
    test = {}
    for c in CONDS:
        if c == "clean":
            s, U, r = sc, Uc, rc; Ur, rr = Uc, rc; qual = np.array([qual_c[(i, "clean")] for i in items])
        else:
            s, U, r, it = _sig(root / f"K14_{c}_outputs", root / f"K14_{c}_outputs"); assert it == items
            _, Ur, rr, it2 = _sig(root / f"K14_{K.PAIRS[c]}_outputs", root / f"K14_{K.PAIRS[c]}_outputs"); assert it2 == items
            qd = K._quality(root / f"K14_{c}_outputs"); qual = np.array([qd[(i, "shown")] for i in items])
        q, m = _q(qt, "fresh", items, c)
        X, Xn = _X(s, U, qual, q)
        test[c] = {"U": U, "right": r, "Ur": Ur, "right_r": rr, "q": q, "q_missing": m, "X": X, "Xn": Xn,
                   "f1": FD.predict(d1, qual) != "clean", "f2": V.flags(d2, qual), "damaged": np.full(len(items), c != "clean")}
    return test


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def report(r, meta):
    T = r["tests"]; f = lambda x: f"{x:+.1f}"  # noqa: E731
    ci = lambda v, nd=1: f"[{v[0]:+.{nd}f}, {v[1]:+.{nd}f}]"  # noqa: E731
    L = ["# Proposal C: ask for a new photo only when it is worth it", "",
         f"Rules: `docs/C_VOI_PREDECLARATION.md`. Trained on 273 Part B questions x 4 (retake = clean); tested on "
         f"{r['n_questions']} fresh questions x 4 with K14's imperfect retakes. Cost per request c = {C_PRIMARY}. "
         f"frozen_voi.json sha256 {meta['frozen_voi_sha256'][:12]}…; K15 csv sha256 {meta['k15_sha256'][:12]}…; "
         f"missing q: train {meta['q_missing_train']}, test {r['signal']['q_missing']}.", "",
         "## Pre-declared readings (pooled four conditions)", "",
         f"- **C-H1** utility VOI − RC1: {f(T['C-H1']['delta_utility_per_100'])} {ci(T['C-H1']['ci95'])} per 100 → "
         f"**{T['C-H1']['verdict']}** (Holm: {'rejected' if T['holm']['C-H1'] else 'not rejected'})",
         f"- **C-H2** risk VOI {T['C-H2']['risk_VOI']:.3f} − RC1 {T['C-H2']['risk_RC1']:.3f} = {T['C-H2']['delta']:+.3f} "
         f"{ci(T['C-H2']['ci95'], 3)} (margin +{H2_MARGIN}) → **{T['C-H2']['verdict']}**",
         f"- **C-H3** utility VOI − VOI-noQ: {f(T['C-H3']['delta_utility_per_100'])} {ci(T['C-H3']['ci95'])} → "
         f"**{T['C-H3']['verdict']}** (Holm: {'rejected' if T['holm']['C-H3'] else 'not rejected'})",
         f"- **Overall:** {r['overall']}", "",
         "## Pooled table (c = 0.10)", "",
         "| Policy | utility per 100 | right per 100 | coverage | risk | requests per 100 | needless per 100 clean | useful | harmful | neutral | useful per request |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for p, m in r["pooled"].items():
        upr = f"{m['useful_per_request']:.2f}" if m.get("useful_per_request") is not None else "–"
        L.append(f"| {p} | {m['utility_per_100']:.1f} | {m['right_per_100']:.1f} | {m['coverage']:.3f} | "
                 f"{(m['risk'] or 0):.3f} | {m['requests_per_100']:.1f} | {m['needless_per_100_clean']:.1f} | "
                 f"{m.get('useful', '–')} | {m.get('harmful', '–')} | {m.get('neutral', '–')} | {upr} |")
    L += ["", "## Per condition (right per 100 / risk / requests per 100)", "",
          "| Policy | " + " | ".join(CONDS) + " |", "|---|" + "---|" * len(CONDS)]
    for p in POLS:
        L.append(f"| {p} | " + " | ".join(
            f"{r['per_condition'][c][p]['right_per_100']:.1f} / {(r['per_condition'][c][p]['risk'] or 0):.3f} / "
            f"{r['per_condition'][c][p]['requests_per_100']:.0f}" for c in CONDS) + " |")
    L += ["", "## Utility per 100 by request cost c (descriptive)", "",
          "| Policy | " + " | ".join(r["c_curve"]) + " |", "|---|" + "---|" * len(r["c_curve"])]
    for p in POLS:
        L.append(f"| {p} | " + " | ".join(f"{r['c_curve'][c][p]:.1f}" for c in r["c_curve"]) + " |")
    L += ["", "## Descriptive comparisons (utility per 100, c = 0.10, 95% CI)", ""]
    for k, v in T.items():
        if "_minus_" in k and "delta_utility_per_100" in v:
            L.append(f"- {k.replace('_minus_', ' − ')}: {f(v['delta_utility_per_100'])} {ci(v['ci95'])}")
    v = T["right_per_100_VOI_minus_RC1"]
    L.append(f"- right answers per 100, VOI − RC1: {f(v['delta'])} {ci(v['ci95'])}")
    s = r["signal"]
    au = lambda x: "–" if x is None else f"{x:.3f}"  # noqa: E731
    L += ["", f"Answerability signal (test): AUROC of 1 − q for 'picture damaged' {au(s['auroc_1mq_damaged'])}, "
          f"for 'retake useful' {au(s['auroc_1mq_retake_useful'])}; mean q " +
          ", ".join(f"{c} {v:.3f}" for c, v in s["mean_q"].items()) + "."]
    return "\n".join(L) + "\n"


def main(argv):
    out = Path(argv[1]); out.mkdir(parents=True, exist_ok=True)
    k15 = Path(argv[2]) / "k15_answerability.csv"; qt = q_table(k15)
    X, Xn, g, miss_tr = train_set(qt)
    mv, mn = fit_ridge(X, g), fit_ridge(Xn, g)
    frozen = {"VOI": {**mv, "features": list(FEATS)}, "VOI_noQ": {**mn, "features": list(FEATS_NOQ)},
              "alpha": ALPHA, "c_primary": C_PRIMARY, "train_cases": int(len(g)), "train_gain_mean": float(g.mean()),
              "k15_sha256": _sha(k15), "rules": "docs/C_VOI_PREDECLARATION.md"}
    FROZEN.write_text(json.dumps(frozen, indent=1))
    test = test_set(qt, argv[3], argv[4])
    t = E4.frozen()["t_answer"]
    r = evaluate(test, t, mv, mn)
    meta = {"frozen_voi_sha256": _sha(FROZEN), "k15_sha256": _sha(k15), "q_missing_train": miss_tr, "t": t}
    (out / "C_report.json").write_text(json.dumps({"meta": meta, "frozen": frozen, "result": r}, indent=1, default=float))
    md = report(r, meta); (out / "C_report.md").write_text(md); print(md); print("C_EVAL_OK")


if __name__ == "__main__":
    main(sys.argv)
