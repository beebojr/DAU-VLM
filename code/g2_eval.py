"""G2: re-certify the answer cutoff on real photos, read by docs/G2_VIZWIZ_RECAL_PREDECLARATION.md.

  python code/g2_eval.py <out_dir> <K17_vizwiz_outputs (calibration)> <K16_vizwiz_outputs (test)>

Every cutoff is fitted on the calibration run (K17) with Learn then Test (innov_eval.ltt_cutoff, alpha 0.20,
delta 0.10) and applied once to the test run (K16). U's weights, the A-OKVQA cutoff and the 0.5 gate are frozen.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import decision_policy as D  # noqa: E402
import innov_eval as IE  # noqa: E402  (ltt_cutoff, ALPHA)
import k14_eval as K  # noqa: E402  (holm)
import vizwiz_eval as VZ  # noqa: E402  (load, three_way, action_table)

ALPHA = IE.ALPHA
GATE = VZ.Q_T
SIG = VZ.SIG
GUARANTEE_B, GUARANTEE_SEED = 2000, 20261108
RULES = ("P0", "P2-frozen", "P2-cal", "S1-cal", "GATE-cal", "Uv-cal")


def _wrong(d):
    return ~np.asarray(d["right"], bool)


def fit(cal, t_frozen):
    """All cutoffs (and U_v) from the calibration set only."""
    w = _wrong(cal); g = np.asarray(cal["q"]) >= GATE
    X = np.column_stack([cal[k] for k in SIG]).astype(float)
    two = 0 < w.sum() < len(w) and min(w.sum(), len(w) - w.sum()) >= D.N_FOLDS   # U_v needs both classes
    oof = D.oof_scores(X, w.astype(int), D.SPLIT_SEED) if two else None
    return {"t_frozen": float(t_frozen),
            "t_U": IE.ltt_cutoff(cal["U"], w),
            "t_s1": IE.ltt_cutoff(cal["s1_wordconf"], w),
            "t_g": IE.ltt_cutoff(np.asarray(cal["U"])[g], w[g]) if g.any() else -np.inf,
            "t_v": IE.ltt_cutoff(oof, w) if two else -np.inf,
            "uv_model": D._fit(X, w.astype(int), D.SPLIT_SEED) if two else None}


def answers(d, f):
    """Answer mask per rule on data d."""
    U = np.asarray(d["U"]); n = len(U)
    Uv = (f["uv_model"].predict_proba(np.column_stack([d[k] for k in SIG]).astype(float))[:, 1]
          if f["uv_model"] is not None else np.full(n, np.inf))                # no refit possible: answers nothing
    return {"P0": np.ones(n, bool), "P2-frozen": U <= f["t_frozen"], "P2-cal": U <= f["t_U"],
            "S1-cal": np.asarray(d["s1_wordconf"]) <= f["t_s1"],
            "GATE-cal": (np.asarray(d["q"]) >= GATE) & (U <= f["t_g"]), "Uv-cal": Uv <= f["t_v"]}


def outcome(d, ans):
    return np.where(ans, np.where(d["right"], 1, -1), 0)


def summary(o):
    o = np.asarray(o); a = o != 0
    return {"coverage": float(a.mean()), "risk": float((o[a] == -1).mean()) if a.any() else None,
            "right_per_100": 100 * float((o == 1).mean()), "phi1": float(o.mean()), "answered": int(a.sum())}


def _risk(o):
    a = o != 0
    return float((o[a] == -1).mean()) if a.any() else np.nan


def guarantee_check(cal, test, f, b=GUARANTEE_B, seed=GUARANTEE_SEED):
    """Refit each cutoff on bootstrap resamples of the calibration set; share whose cutoff keeps test risk <= ALPHA."""
    rng = np.random.default_rng(seed); n = len(cal["U"]); w = _wrong(cal)
    U, s1, q = np.asarray(cal["U"]), np.asarray(cal["s1_wordconf"]), np.asarray(cal["q"])
    Ut, s1t, qt = np.asarray(test["U"]), np.asarray(test["s1_wordconf"]), np.asarray(test["q"])
    sh = np.where(test["right"], 1, -1)
    res = {k: {"kept": 0, "none_certified": 0, "risks": []} for k in ("P2-cal", "S1-cal", "GATE-cal")}
    for _ in range(b):
        k = rng.integers(0, n, n); wk = w[k]; gk = q[k] >= GATE
        cuts = {"P2-cal": (IE.ltt_cutoff(U[k], wk), Ut, np.ones(len(Ut), bool)),
                "S1-cal": (IE.ltt_cutoff(s1[k], wk), s1t, np.ones(len(Ut), bool)),
                "GATE-cal": (IE.ltt_cutoff(U[k][gk], wk[gk]) if gk.any() else -np.inf, Ut, qt >= GATE)}
        for name, (t, s, m) in cuts.items():
            if not np.isfinite(t):
                res[name]["none_certified"] += 1; res[name]["kept"] += 1; continue
            r = _risk(np.where(m & (s <= t), sh, 0))
            if np.isnan(r) or r <= ALPHA + 1e-12:
                res[name]["kept"] += 1
            res[name]["risks"].append(None if np.isnan(r) else r)
    out = {}
    for name, v in res.items():
        rs = [x for x in v["risks"] if x is not None]
        cert = b - v["none_certified"]                     # a resample with no certified cutoff answers nothing
        out[name] = {"share_kept": v["kept"] / b, "none_certified": v["none_certified"], "b": b,
                     "share_kept_certified": (v["kept"] - v["none_certified"]) / cert if cert else None,
                     "median_test_risk": float(np.median(rs)) if rs else None}
    return out


def evaluate(cal, test, t_frozen, b=D.B, gb=GUARANTEE_B):
    f = fit(cal, t_frozen)
    At, Ac = answers(test, f), answers(cal, f)
    Ot = {r: outcome(test, At[r]) for r in RULES}
    n = len(test["U"]); idx = D._boot_idx(n, b); T = {}

    def boot(fn):
        v = np.array([fn(k) for k in idx], float); v = v[~np.isnan(v)]
        return v, ([float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [None, None])

    # G2-H1: threshold check on the risk of P2-cal
    if not np.isfinite(f["t_U"]):
        T["G2-H1"] = {"risk": None, "ci95": [None, None], "verdict": "not certified"}
    else:
        o = Ot["P2-cal"]; r = _risk(o); _, ci = boot(lambda k: _risk(o[k]))
        T["G2-H1"] = {"risk": r, "ci95": ci,
                      "verdict": ("kept" if ci[1] is not None and ci[1] <= ALPHA + 1e-12 else
                                  "kept (point only)" if r <= ALPHA + 1e-12 else "broken")}
    a2, a1 = At["P2-cal"], At["S1-cal"]
    r2, rg = Ot["P2-cal"] == 1, Ot["GATE-cal"] == 1
    fam = {"G2-H2": lambda k: float(a2[k].mean() - a1[k].mean()),
           "G2-H3": lambda k: 100 * float(rg[k].mean() - r2[k].mean())}
    full = np.arange(n)
    for h, fn in fam.items():
        dd = fn(full); v, ci = boot(fn)
        T[h] = {"delta": float(dd), "ci95": ci, "p_one_sided": float((v <= 0).mean()),
                "verdict": "supported" if ci[0] > 0 else "directional" if dd > 0 else "not supported"}
    T["holm"] = K.holm({h: T[h]["p_one_sided"] for h in fam})
    gate_risk = summary(Ot["GATE-cal"])["risk"]
    ok = lambda h: T[h]["verdict"] == "supported"  # noqa: E731
    overall = [("re-certifying the cutoff on real photos restores the risk promise"
                if T["G2-H1"]["verdict"].startswith("kept") else
                "re-certifying the cutoff on real photos does not restore the risk promise"
                + (" (no cutoff certified)" if T["G2-H1"]["verdict"] == "not certified" else "")),
               ("the combined score earns its place on real photos" if ok("G2-H2") else
                "on real photos word confidence does as well as the combined score once both are certified"),
               ("the answerability gate adds right answers" if ok("G2-H3") and gate_risk is not None
                and gate_risk <= ALPHA + 1e-12 else "the answerability gate is not shown to add right answers")]
    res = {"n_cal": len(cal["U"]), "n_test": n, "alpha": ALPHA, "delta": IE.DELTA,
           "cutoffs": {k: (float(v) if np.isfinite(v) else None) for k, v in f.items() if k.startswith("t_")},
           "tests": T, "overall": overall,
           "test": {r: summary(Ot[r]) for r in RULES},
           "calibration": {r: summary(outcome(cal, Ac[r])) for r in RULES}}
    res["guarantee_check"] = guarantee_check(cal, test, f, gb)
    res["three_way_cal_t"] = VZ.action_table(VZ.three_way(test["U"], f["t_U"], np.asarray(test["q"]) < GATE),
                                             test["unans"], test["right"])
    cat = np.asarray(test["category"]); res["by_category"] = {}
    for c in VZ.CATS:
        m = cat == c
        if m.any():
            res["by_category"][c] = {"n": int(m.sum()),
                                     **{r: summary(Ot[r][m]) for r in ("P2-frozen", "P2-cal", "GATE-cal")}}
    res["sanity"] = {nm: {"error_rate": float(_wrong(d).mean()), "unanswerable": float(np.mean(d["unans"])),
                          "mean_U": float(np.mean(d["U"])), "q_missing": int(d.get("q_missing", 0))}
                     for nm, d in (("calibration", cal), ("test", test))}
    return res


def _f(x, nd=3, sign=False):
    if x is None:
        return "—"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def report(r):
    T = r["tests"]; L = ["# G2 (K17): re-certified answer cutoff on real photos (VizWiz-VQA)", "",
                         f"Rules: `docs/G2_VIZWIZ_RECAL_PREDECLARATION.md`. Calibration {r['n_cal']} questions (K17), "
                         f"test {r['n_test']} (K16's). Learn then Test, wrong share ≤ {r['alpha']:.2f} with probability "
                         f"≥ {1 - r['delta']:.2f}. Nothing fitted on the test set.", "",
                         "## Cutoffs (fitted on calibration)", "",
                         "| Cutoff | value |", "|---|---|"]
    L += [f"| {k} | {_f(v, 4)} |" for k, v in r["cutoffs"].items()]
    h1 = T["G2-H1"]
    L += ["", "## Pre-declared readings", "",
          f"- **G2-H1** risk of P2-cal on test {_f(h1['risk'])} [{_f(h1['ci95'][0])}, {_f(h1['ci95'][1])}] → **{h1['verdict']}**"]
    for h, lab in (("G2-H2", "coverage P2-cal − S1-cal"), ("G2-H3", "right per 100 GATE-cal − P2-cal")):
        nd = 1 if h == "G2-H3" else 3
        L.append(f"- **{h}** {lab} = {_f(T[h]['delta'], nd, True)} [{_f(T[h]['ci95'][0], nd, True)}, "
                 f"{_f(T[h]['ci95'][1], nd, True)}] → **{T[h]['verdict']}** (Holm: "
                 f"{'rejected' if T['holm'][h] else 'not rejected'})")
    L += ["- **Overall:** " + "; ".join(r["overall"]), "",
          "## Rules on the test set (descriptive)", "",
          "| Rule | coverage | risk | right per 100 | Φ₁ | calibration risk |", "|---|---|---|---|---|---|"]
    for k, v in r["test"].items():
        L.append(f"| {k} | {_f(v['coverage'])} | {_f(v['risk'])} | {v['right_per_100']:.1f} | {_f(v['phi1'], 3, True)} "
                 f"| {_f(r['calibration'][k]['risk'])} |")
    L += ["", "## Guarantee check (2,000 resamples of the calibration set; share whose cutoff keeps test risk ≤ 0.20)", "",
          "| Rule | share kept (all) | share kept (certified only) | none certified | median test risk |",
          "|---|---|---|---|---|"]
    for k, v in r["guarantee_check"].items():
        L.append(f"| {k} | {v['share_kept']:.3f} | {_f(v['share_kept_certified'])} | {v['none_certified']} "
                 f"| {_f(v['median_test_risk'])} |")
    tw = r["three_way_cal_t"]
    L += ["", f"## Three-way 3W-q with the re-certified cutoff (descriptive) — request precision "
          f"{_f(tw['request_precision'])}, recall {_f(tw['request_recall'])}; wrong answers to unanswerable "
          f"{tw['wrong_answers_to_unanswerable']}", "", "| Truth | answer | request | abstain |", "|---|---|---|---|"]
    for truth, row in tw["table"].items():
        L.append(f"| {truth} | {row['answer']} | {row['request']} | {row['abstain']} |")
    L += ["", "## By category (test)", "", "| Category | n | P2-frozen cov / risk | P2-cal cov / risk | GATE-cal cov / risk |",
          "|---|---|---|---|---|"]
    for c, v in r["by_category"].items():
        L.append(f"| {c} | {v['n']} | " + " | ".join(f"{_f(v[p]['coverage'])} / {_f(v[p]['risk'])}"
                                                     for p in ("P2-frozen", "P2-cal", "GATE-cal")) + " |")
    s = r["sanity"]
    L += ["", "Sanity (calibration vs test): error rate " + f"{_f(s['calibration']['error_rate'])} vs {_f(s['test']['error_rate'])}; "
          f"unanswerable {_f(s['calibration']['unanswerable'])} vs {_f(s['test']['unanswerable'])}; mean U "
          f"{_f(s['calibration']['mean_U'])} vs {_f(s['test']['mean_U'])}; missing q {s['calibration']['q_missing']} / "
          f"{s['test']['q_missing']}."]
    return "\n".join(L) + "\n"


def main(argv):
    out = Path(argv[1]); out.mkdir(parents=True, exist_ok=True)
    cal, t = VZ.load(argv[2]); test, t2 = VZ.load(argv[3]); assert t == t2
    r = evaluate(cal, test, t)
    (out / "G2_report.json").write_text(json.dumps(r, indent=1, default=float))
    md = report(r); (out / "G2_report.md").write_text(md); print(md); print("G2_EVAL_OK")


if __name__ == "__main__":
    main(sys.argv)
