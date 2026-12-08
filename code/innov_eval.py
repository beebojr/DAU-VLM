"""E-series: three computer-only innovations on saved data (pre-declared in docs/E_SERIES_PREDECLARATION.md).

  E1  cheap-first cascade: pay for the expensive signals (s3, s4) only when the cheap ones (s1, s2) are unsure.
  E2  Learn-then-Test cutoff: risk <= alpha among answered with probability >= 1 - delta.
  E3  keeping that guarantee on hard images (E3a one shared cutoff; E3b per-condition cutoffs, ideal detector).

  python code/innov_eval.py <out_dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binom

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import decision_policy as D  # noqa: E402
import run_decision as R  # noqa: E402
import stress_eval as S  # noqa: E402

K06B, K07, K08 = ROOT / "notebooks/runs/K06b_run1", ROOT / "results/decision/K07_outputs", ROOT / "notebooks/runs/K08_run3"
K09 = {c: ROOT / f"notebooks/runs/K09_{c}" for c in ("blur", "occlude", "lowlight")}
CHEAP = ["s1_wordconf", "s2_selfcheck"]
FULL = R.SIG4
ALPHA, DELTA = 0.20, 0.10
CHEAP_PASSES, EXPENSIVE_PASSES = 2, 20
SEEDS = range(1, 201)
LTT_LEVELS = np.round(np.arange(0.10, 1.0001, 0.05), 2)


# ----------------------------------------------------------------------------- shared helpers
def ltt_cutoff(scores, wrong, alpha=ALPHA, delta=DELTA, grid=None):
    """Fixed-sequence Learn then Test. Returns the last rejected cutoff, or -inf if the first is not rejected."""
    s = np.asarray(scores, float); w = np.asarray(wrong, bool)
    grid = np.quantile(s, LTT_LEVELS) if grid is None else grid
    chosen = -np.inf
    for lam in grid:
        sel = s <= lam
        n, k = int(sel.sum()), int(w[sel].sum())
        if n and binom.cdf(k, n, alpha) > delta:
            break
        chosen = float(lam)
    return chosen


def ltt_cutoff_groups(groups, alpha=ALPHA, delta=DELTA):
    """E3a: one cutoff that must pass in every group, each at delta / len(groups). groups = [(scores, wrong), ...]."""
    pooled = np.concatenate([g[0] for g in groups])
    grid = np.quantile(pooled, LTT_LEVELS)
    chosen = -np.inf
    for lam in grid:
        ok = True
        for s, w in groups:
            sel = s <= lam
            n, k = int(sel.sum()), int(w[sel].sum())
            if n and binom.cdf(k, n, alpha) > delta / len(groups):
                ok = False
                break
        if not ok:
            break
        chosen = float(lam)
    return chosen


def risk_cov(U, wrong, t):
    ans = U <= t
    n = int(ans.sum())
    return (float(wrong[ans].mean()) if n else 0.0), n / len(U), n


def eff(answer_mask, right):
    e = np.zeros(len(right)); e[answer_mask] = np.where(right[answer_mask], 1.0, -1.0)
    return e


def _ci(v):
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


# ----------------------------------------------------------------------------- E1
def cascade_choose(oc, of, w, right, t_full):
    grid = np.quantile(oc, np.round(np.arange(0, 1.0001, 0.025), 3))
    base = eff(of <= t_full, right).mean()
    best = None
    for i, lo in enumerate(grid):
        for hi in grid[i:]:
            exp_ = (oc > lo) & (oc < hi)
            ans = (oc <= lo) | (exp_ & (of <= t_full))
            if not ans.any() or w[ans].mean() > ALPHA + 1e-12:
                continue
            phi = eff(ans, right).mean()
            if phi < base - 0.01 - 1e-12:
                continue
            key = (exp_.mean(), -phi)
            if best is None or key < best[0]:
                best = (key, float(lo), float(hi))
    return (best[1], best[2]) if best else (-np.inf, -np.inf)


def cascade_once(d, seed):
    w = d.wrong.astype(int); right = d.right_a0
    A, Bt = D.split_ab(w, seed)
    Xc = np.column_stack([d.signals[k] for k in CHEAP]).astype(float)
    Xf = np.column_stack([d.signals[k] for k in FULL]).astype(float)
    oc, of = D.oof_scores(Xc[A], w[A], seed), D.oof_scores(Xf[A], w[A], seed)
    t_full = D.choose_t_answer(of, w[A], ALPHA)
    t_cheap = D.choose_t_answer(oc, w[A], ALPHA)
    lo, hi = cascade_choose(oc, of, w[A].astype(bool), right[A], t_full)
    UcB = D._fit(Xc[A], w[A], seed).predict_proba(Xc[Bt])[:, 1]
    UfB = D._fit(Xf[A], w[A], seed).predict_proba(Xf[Bt])[:, 1]
    expB = (UcB > lo) & (UcB < hi)
    ans_casc = (UcB <= lo) | (expB & (UfB <= t_full))
    rB = right[Bt]
    return {"A": A, "B": Bt, "c_lo": lo, "c_hi": hi, "t_full": t_full, "t_cheap": t_cheap,
            "auroc_cheap_B": D.auroc(UcB, ~rB), "auroc_full_B": D.auroc(UfB, ~rB),
            "e_casc": eff(ans_casc, rB), "e_full": eff(UfB <= t_full, rB), "e_cheap": eff(UcB <= t_cheap, rB),
            "e_always": eff(np.ones(len(rB), bool), rB), "exp_share": float(expB.mean())}


def summ(e):
    m = D.summarise(e)
    return {k: m[k] for k in ("answered", "coverage", "risk", "phi1")}


def e1(d, tag, b=D.B):
    r = cascade_once(d, D.SPLIT_SEED)
    idx = D._boot_idx(len(r["B"]), b)
    diff = r["e_casc"] - r["e_full"]
    ci = _ci(diff[idx].mean(1))
    delta = float(diff.mean())
    share = r["exp_share"]
    verdict = ("supported" if ci[0] > -0.02 and share <= 0.60 else
               "directional" if delta >= -0.02 and share <= 0.60 else "not supported")
    pol = {p: {**summ(r[k]), "phi1_ci95": _ci(r[k][idx].mean(1))}
           for p, k in (("always_answer", "e_always"), ("U_full_one_cutoff", "e_full"),
                        ("cheap_only", "e_cheap"), ("cascade", "e_casc"))}
    passes = CHEAP_PASSES + EXPENSIVE_PASSES * share
    rows = []
    for s in SEEDS:
        q = cascade_once(d, s)
        dd = float((q["e_casc"] - q["e_full"]).mean())
        rows.append({"seed": s, "delta": dd, "share": q["exp_share"], "ok": dd >= -0.02 and q["exp_share"] <= 0.60})
    return {"tag": tag, "c_lo": r["c_lo"], "c_hi": r["c_hi"], "t_full": r["t_full"], "t_cheap": r["t_cheap"],
            "auroc_cheap_B": r["auroc_cheap_B"], "auroc_full_B": r["auroc_full_B"], "policies": pol,
            "delta_phi1": delta, "delta_ci95": ci, "expensive_share": share, "passes_per_question": passes,
            "saving_vs_full": 1 - passes / (CHEAP_PASSES + EXPENSIVE_PASSES), "verdict": verdict,
            "resplits": {"n": len(rows), "share_ok": float(np.mean([x["ok"] for x in rows])),
                         "delta_mean": float(np.mean([x["delta"] for x in rows])),
                         "share_mean": float(np.mean([x["share"] for x in rows]))}}


# ----------------------------------------------------------------------------- E2
def e2(d, b=D.B):
    w = d.wrong.astype(int)
    X = np.column_stack([d.signals[k] for k in FULL]).astype(float)
    rows = []
    for s in SEEDS:
        A, Bt = D.split_ab(w, s)
        oof = D.oof_scores(X[A], w[A], s)
        UB = D._fit(X[A], w[A], s).predict_proba(X[Bt])[:, 1]
        wB = d.wrong[Bt]
        tp, tl = D.choose_t_answer(oof, w[A], ALPHA), ltt_cutoff(oof, w[A].astype(bool))
        rp, cp, _ = risk_cov(UB, wB, tp); rl, cl, _ = risk_cov(UB, wB, tl)
        rows.append({"seed": s, "plain_risk": rp, "plain_cov": cp, "ltt_risk": rl, "ltt_cov": cl})
    share = lambda k: float(np.mean([x[k] <= ALPHA + 1e-12 for x in rows]))
    res = {"n_splits": len(rows), "plain_share_kept": share("plain_risk"), "ltt_share_kept": share("ltt_risk"),
           "plain_cov_mean": float(np.mean([x["plain_cov"] for x in rows])),
           "ltt_cov_mean": float(np.mean([x["ltt_cov"] for x in rows])),
           "plain_risk_mean": float(np.mean([x["plain_risk"] for x in rows])),
           "ltt_risk_mean": float(np.mean([x["ltt_risk"] for x in rows]))}
    res["verdict"] = "supported" if res["ltt_share_kept"] >= 0.90 else "not supported"
    # D02's own split, with bootstrap CIs, plus secondary targets
    A, Bt = D.split_ab(w, D.SPLIT_SEED)
    oof = D.oof_scores(X[A], w[A], D.SPLIT_SEED)
    UB = D._fit(X[A], w[A], D.SPLIT_SEED).predict_proba(X[Bt])[:, 1]
    rB = d.right_a0[Bt]
    idx = D._boot_idx(len(Bt), b)
    own = {}
    for a in (0.10, 0.20, 0.30):
        for name, t in (("plain", D.choose_t_answer(oof, w[A], a)), ("ltt", ltt_cutoff(oof, w[A].astype(bool), a))):
            e = eff(UB <= t, rB)
            own[f"{name}_{a:.2f}"] = {**summ(e), "cutoff": t, "phi1_ci95": _ci(e[idx].mean(1))}
    res["d02_split"] = own
    res["oof_A"] = oof; res["A"] = A
    return res


# ----------------------------------------------------------------------------- E3
def e3(det=None):
    """det: optional {condition: array of detected classes, aligned with Part B} from the E4 detector."""
    clean = S.fit_clean(K06B, K07)
    d, Bt = clean["data"], clean["B"]
    w = d.wrong.astype(int)
    A = D.split_ab(w, D.SPLIT_SEED)[0]
    X = np.column_stack([d.signals[k] for k in FULL]).astype(float)
    oofA = D.oof_scores(X[A], w[A], D.SPLIT_SEED)
    wA = d.wrong[A]
    t_clean_ltt = ltt_cutoff(oofA, wA)
    U = {"clean": clean["U_B"]}; W = {"clean": d.wrong[Bt]}
    for c, p in K09.items():
        s, ra, _, ex, it = R.load_d02(p, p, "lave")
        assert it == clean["items_B"]
        U[c] = clean["model"].predict_proba(np.column_stack([s[k] for k in FULL]).astype(float))[:, 1]
        W[c] = ~ra
    conds = list(K09)
    rows = []
    for s in SEEDS:
        B1, B2 = D.split_ab(W["clean"].astype(int), s)
        t_b = {"clean": t_clean_ltt, **{c: ltt_cutoff(U[c][B1], W[c][B1]) for c in conds}}
        t_a = ltt_cutoff_groups([(oofA, wA)] + [(U[c][B1], W[c][B1]) for c in conds], delta=DELTA)
        row = {"seed": s, "t_shared": t_a, **{f"t_{c}": t_b[c] for c in conds}}
        for c in ["clean"] + conds:
            pols = [("plain", clean["t_answer"]), ("cleanltt", t_clean_ltt), ("shared", t_a), ("percond", t_b[c])]
            if det is not None:
                pols.append(("detected", np.array([t_b[k] for k in det[c]])[B2]))
            for name, t in pols:
                r, cv, n = risk_cov(U[c][B2], W[c][B2], t)
                row[f"{c}_{name}_risk"], row[f"{c}_{name}_cov"] = r, cv
        rows.append(row)
    out = {"n_splits": len(rows), "t_clean_ltt": t_clean_ltt, "t_plain": clean["t_answer"], "summary": {}}
    for c in ["clean"] + conds:
        for name in ("plain", "cleanltt", "shared", "percond") + (("detected",) if det is not None else ()):
            rk = np.array([x[f"{c}_{name}_risk"] for x in rows]); cv = np.array([x[f"{c}_{name}_cov"] for x in rows])
            out["summary"][f"{c}_{name}"] = {"share_risk_le_alpha": float((rk <= ALPHA + 1e-12).mean()),
                                             "risk_mean": float(rk.mean()), "cov_mean": float(cv.mean())}
    sm = out["summary"]
    out["E3_H1"] = {"share": sm["blur_percond"]["share_risk_le_alpha"],
                    "verdict": "supported" if sm["blur_percond"]["share_risk_le_alpha"] >= 0.90 else "not supported"}
    out["E3_H2"] = {"verdict": "holds by construction (amendment 2)",
                    "clean_cov_percond": sm["clean_percond"]["cov_mean"], "clean_cov_cleanltt": sm["clean_cleanltt"]["cov_mean"],
                    "clean_cov_shared": sm["clean_shared"]["cov_mean"]}
    if det is not None:
        ok = (sm["blur_detected"]["share_risk_le_alpha"] >= 0.90 and
              abs(sm["clean_detected"]["cov_mean"] - sm["clean_percond"]["cov_mean"]) <= 0.05)
        out["E4_H2"] = {"blur_share": sm["blur_detected"]["share_risk_le_alpha"],
                        "clean_cov_detected": sm["clean_detected"]["cov_mean"],
                        "clean_cov_ideal": sm["clean_percond"]["cov_mean"],
                        "verdict": "supported" if ok else "not supported"}
    return out


CLASSES = ("clean", "blur", "occlude", "lowlight")
QFEAT = ["log_lap_var", "mean_grey", "std_grey", "sharp_per_contrast", "grey128_share"]


def e4_detector(csv_path):
    """E4-H1: train the picture-quality detector on Part-A images, test on Part-B images."""
    import csv
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    rows = list(csv.DictReader(open(csv_path)))
    feat = {(int(r["item"]), r["condition"]): [float(r[k]) for k in QFEAT] for r in rows}
    s, ra, rt, ex, it = R.load_d02(K06B, K07, "lave"); d = R.make(s, ra, rt, it, 10)
    A, Bt = D.split_ab(d.wrong.astype(int), D.SPLIT_SEED)
    iA, iB = [it[j] for j in A], [it[j] for j in Bt]
    Xa = np.array([feat[(i, c)] for i in iA for c in CLASSES]); ya = np.array([c for i in iA for c in CLASSES])
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(Xa, ya)
    det, acc = {}, {}
    for c in CLASSES:
        det[c] = clf.predict(np.array([feat[(i, c)] for i in iB]))
        acc[c] = float((det[c] == c).mean())
    return {"accuracy": acc, "verdict": "supported" if min(acc.values()) >= 0.95 else "not supported",
            "confusion": {c: {k: int((det[c] == k).sum()) for k in CLASSES} for c in CLASSES}}, det


# ----------------------------------------------------------------------------- report
def f(x, sign=False, nd=3):
    if x is None:
        return "—"
    if isinstance(x, float) and not np.isfinite(x):
        return "none (abstain on all)"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def report(r1, r1b, r2, r3):
    L = ["# E-series results (computer-only innovations)", "",
         "Rules: `docs/E_SERIES_PREDECLARATION.md` (frozen 3 Nov 2026, amendments 1–3 before any real-data number).", ""]
    for r in (r1, r1b):
        L += [f"## E1 cheap-first cascade — {r['tag']}", "",
              f"AUROC on Part B: cheap score (s1, s2) {f(r['auroc_cheap_B'])}, full U {f(r['auroc_full_B'])}. "
              f"Cascade bands from Part A: answer if cheap ≤ {f(r['c_lo'])}, abstain if cheap ≥ {f(r['c_hi'])}, else compute s3, s4.", "",
              "| Policy (Part B) | answered | coverage | risk | Phi_1 [95% CI] |", "|---|---|---|---|---|"]
        for p, m in r["policies"].items():
            L.append(f"| {p} | {m['answered']} | {f(m['coverage'])} | {f(m['risk'])} | {f(m['phi1'], True)} "
                     f"[{f(m['phi1_ci95'][0], True)}, {f(m['phi1_ci95'][1], True)}] |")
        L += ["", f"- Questions sent to the expensive stage: **{r['expensive_share']:.1%}**; model passes per question "
              f"{r['passes_per_question']:.1f} instead of 22 (saving **{r['saving_vs_full']:.0%}**).",
              f"- Phi_1(cascade) − Phi_1(full U): {f(r['delta_phi1'], True)} [{f(r['delta_ci95'][0], True)}, "
              f"{f(r['delta_ci95'][1], True)}] → **E1-H1 {r['verdict']}**",
              f"- 200 re-splits: both conditions met in {r['resplits']['share_ok']:.0%}; mean difference "
              f"{f(r['resplits']['delta_mean'], True)}; mean expensive share {r['resplits']['share_mean']:.1%}.", ""]
    L += ["## E2 guaranteed cutoff (Learn then Test, risk ≤ 0.20 with probability ≥ 0.90)", "",
          "| Cutoff | splits keeping risk ≤ 0.20 (of 200) | mean risk | mean coverage |", "|---|---|---|---|",
          f"| Plain (D02's rule) | {r2['plain_share_kept']:.0%} | {f(r2['plain_risk_mean'])} | {f(r2['plain_cov_mean'])} |",
          f"| Learn then Test | {r2['ltt_share_kept']:.0%} | {f(r2['ltt_risk_mean'])} | {f(r2['ltt_cov_mean'])} |", "",
          f"**E2-H1 {r2['verdict']}.**", "", "D02's own split:", "",
          "| Rule | target | cutoff | coverage | risk | Phi_1 [95% CI] |", "|---|---|---|---|---|---|"]
    for k, m in r2["d02_split"].items():
        name, a = k.split("_")
        L.append(f"| {name} | {a} | {f(m['cutoff'])} | {f(m['coverage'])} | {f(m['risk'])} | {f(m['phi1'], True)} "
                 f"[{f(m['phi1_ci95'][0], True)}, {f(m['phi1_ci95'][1], True)}] |")
    sm = r3["summary"]
    L += ["", "## E3 keeping the guarantee on hard images (200 halvings of Part B; test half only)", "",
          "| Condition | Cutoff | splits with risk ≤ 0.20 | mean risk | mean coverage |", "|---|---|---|---|---|"]
    names = {"plain": "D02 plain (clean)", "cleanltt": "E2 LTT (clean only)", "shared": "E3a one shared LTT",
             "percond": "E3b per-condition LTT (ideal detector)"}
    for c in ("clean", "blur", "occlude", "lowlight"):
        for n in ("plain", "cleanltt", "shared", "percond"):
            m = sm[f"{c}_{n}"]
            L.append(f"| {c} | {names[n]} | {m['share_risk_le_alpha']:.0%} | {f(m['risk_mean'])} | {f(m['cov_mean'])} |")
    L += ["", f"- **E3-H1** (blur, E3b): {r3['E3_H1']['share']:.0%} of splits keep risk ≤ 0.20 → **{r3['E3_H1']['verdict']}**.",
          f"- **E3-H2**: {r3['E3_H2']['verdict']}. Clean coverage: per-condition {f(r3['E3_H2']['clean_cov_percond'])}, "
          f"clean-only LTT {f(r3['E3_H2']['clean_cov_cleanltt'])}, shared cutoff {f(r3['E3_H2']['clean_cov_shared'])} "
          "(the price of having no detector).", ""]
    return "\n".join(L)


def report_e4(h1, r3):
    sm = r3["summary"]
    L = ["## E4 real picture-quality detector (K11 features)", "",
         "| True condition | detector accuracy on Part B | detected as (clean / blur / occlude / lowlight) |", "|---|---|---|"]
    for c in CLASSES:
        L.append(f"| {c} | {h1['accuracy'][c]:.1%} | " + " / ".join(str(h1['confusion'][c][k]) for k in CLASSES) + " |")
    L += ["", f"**E4-H1 {h1['verdict']}.**", "",
          "| Condition | Cutoff | splits with risk ≤ 0.20 | mean risk | mean coverage |", "|---|---|---|---|---|"]
    for c in CLASSES:
        for n, lab in (("percond", "ideal detector (E3b)"), ("detected", "real detector (E4)")):
            m = sm[f"{c}_{n}"]
            L.append(f"| {c} | {lab} | {m['share_risk_le_alpha']:.0%} | {f(m['risk_mean'])} | {f(m['cov_mean'])} |")
    e = r3["E4_H2"]
    L += ["", f"- **E4-H2**: blur keeps risk ≤ 0.20 in {e['blur_share']:.0%} of splits; clean coverage {f(e['clean_cov_detected'])} "
          f"vs ideal {f(e['clean_cov_ideal'])} → **{e['verdict']}**.", ""]
    return "\n".join(L)


def main(argv):
    out = Path(argv[0]); out.mkdir(parents=True, exist_ok=True)
    if len(argv) > 1:                                             # E4 only, once K11's features exist
        h1, det = e4_detector(argv[1])
        r3 = e3(det)
        (out / "E4_report.md").write_text(report_e4(h1, r3))
        D.dump({"E4_H1": h1, "E3_with_detector": r3}, out / "E4_report.json")
        print((out / "E4_report.md").read_text())
        return
    s, ra, rt, ex, it = R.load_d02(K06B, K07, "lave"); d7 = R.make(s, ra, rt, it, 10)
    s, ra, rt, ex, it = R.load_d02(K08, K08, "lave"); d3 = R.make(s, ra, rt, it, 10)
    r1, r1b = e1(d7, "7B (D02 data)"), e1(d3, "3B (D03 data)")
    r2 = e2(d7); r2.pop("oof_A"); r2.pop("A")
    r3 = e3()
    (out / "E_report.md").write_text(report(r1, r1b, r2, r3))
    D.dump({"E1_7B": r1, "E1_3B": r1b, "E2": r2, "E3": r3}, out / "E_report.json")
    print((out / "E_report.md").read_text())


if __name__ == "__main__":
    main(sys.argv[1:])
