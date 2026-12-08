"""K09 evaluation: the combined score U and D02's cutoffs, learned on clean images, applied to hard images.

Pre-declared in docs/K09_STRESS_PREDECLARATION.md (1 Nov 2026, before any K09 run).

  python code/stress_eval.py <out_dir> <k06b_dir> <k07_dir> blur=<K09 blur outputs> occlude=<dir> lowlight=<dir>

Writes K09_report.md, K09_report.json and K09_risk_coverage.png/.pdf. Any subset of the conditions may be given.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import decision_policy as D  # noqa: E402
import run_decision as R  # noqa: E402

SIG = R.SIG4
TARGET = D.PRIMARY_TARGET
SAFE_RISK = TARGET + 0.05
HOLD_AUROC = 0.70


def fit_clean(k06b_dir, k07_dir):
    """D02 on clean images: the fitted U, its cutoffs and the best single signal. Asserted equal to D02's procedure."""
    s, ra, rt, ex, it = R.load_d02(k06b_dir, k07_dir, "lave")
    d = R.make(s, ra, rt, it, 10)
    w = d.wrong.astype(int)
    A, Bt = D.split_ab(w, D.SPLIT_SEED)
    X = np.column_stack([d.signals[k] for k in SIG]).astype(float)
    model = D._fit(X[A], w[A], D.SPLIT_SEED)
    oof = D.oof_scores(X[A], w[A], D.SPLIT_SEED)
    t_ans = D.choose_t_answer(oof, w[A], TARGET)
    t_abs = D.choose_t_abstain(oof, t_ans, d.right_a0[A], d.right_retry[A], d.retry_ok[A])
    au_a = {k: D.auroc(d.signals[k][A], w[A]) for k in SIG}
    best = max(au_a, key=lambda k: au_a[k])
    t1 = D.choose_t_answer(d.signals[best][A], w[A], TARGET)
    ref = D.run_once(d, SIG, TARGET, D.SPLIT_SEED)                # D02's own procedure: must agree exactly
    U_B = model.predict_proba(X[Bt])[:, 1]
    assert np.array_equal(ref["B"], Bt) and np.allclose(ref["U_B"], U_B, rtol=0, atol=1e-12)
    assert (ref["t_answer"], ref["t_abstain"], ref["best_single"], ref["t_single"]) == (t_ans, t_abs, best, t1)
    return {"model": model, "t_answer": t_ans, "t_abstain": t_abs, "best": best, "t_single": t1,
            "items_B": [it[j] for j in Bt], "data": d, "B": Bt, "U_B": U_B, "question": [ex["question"][j] for j in Bt]}


def policies(U, single, t, right_a0, right_retry, retry_ok):
    acts = {"P0_always_answer": np.full(len(U), "answer", dtype=object),
            "P1_best_single": np.where(single <= t["t_single"], "answer", "abstain").astype(object),
            "P2_U_one_cutoff": np.where(U <= t["t_answer"], "answer", "abstain").astype(object),
            "P3_three_way": D.actions(U, t["t_answer"], t["t_abstain"], retry_ok)}
    k = int((acts["P3_three_way"] != "abstain").sum())
    m = np.full(len(U), "abstain", dtype=object); m[np.argsort(U, kind="mergesort")[:k]] = "answer"
    acts["P2m_U_matched_coverage"] = m
    return acts, {p: D.outcome_effects(a, right_a0, right_retry) for p, a in acts.items()}


def _cov_risk(e, idx):
    ans = (e != 0)[idx]; wr = (e < 0)[idx]
    with np.errstate(invalid="ignore", divide="ignore"):
        return ans.mean(1), wr.sum(1) / ans.sum(1)


def _verdict_ci(delta, ci, above="supported"):
    if ci[0] is not None and ci[0] > 0:
        return above
    return "directional" if delta > 0 else "not supported"


def evaluate_condition(clean, deg_dir, cond, b=D.B):
    s, ra, rt, ex, it = R.load_d02(deg_dir, deg_dir, "lave")
    assert it == clean["items_B"], f"{cond}: the run covers different questions than D02's Part B"
    assert ex["question"] == clean["question"], f"{cond}: questions differ"
    d = clean["data"]; Bt = clean["B"]
    X = np.column_stack([s[k] for k in SIG]).astype(float)
    U = clean["model"].predict_proba(X)[:, 1]
    wr_d, wr_c = ~ra, d.wrong[Bt]
    rr, ok, _ = rt[10]
    acts, eff = policies(U, s[clean["best"]], clean, ra, rr, ok)
    acts_c, eff_c = policies(clean["U_B"], d.signals[clean["best"]][Bt], clean, d.right_a0[Bt], d.right_retry[Bt],
                             d.retry_ok[Bt])
    idx = D._boot_idx(len(Bt), b)
    out = {"condition": cond, "n": len(it), "fp32_items": None}
    # S-H0
    de = wr_d.astype(float) - wr_c.astype(float)
    out["S_H0"] = {"error_clean": float(wr_c.mean()), "error_hard": float(wr_d.mean()), "delta": float(de.mean()),
                   "ci95": D._ci(de[idx].mean(1))}
    out["S_H0"]["verdict"] = "real" if out["S_H0"]["ci95"][0] > 0 else "too mild"
    # S-H1
    single = s[clean["best"]]
    au = D.auroc(U, wr_d); au_s = D.auroc(single, wr_d)
    bu = np.array([D.auroc(U[k], wr_d[k]) for k in idx]); bs = np.array([D.auroc(single[k], wr_d[k]) for k in idx])
    ci_u = D._ci(bu); ci_d = D._ci(bu - bs)
    out["S_H1"] = {"auroc_U": au, "ci95": ci_u, "auroc_U_clean": D.auroc(clean["U_B"], wr_c),
                   "auroc_best_single": au_s, "best_single": clean["best"], "delta_vs_single": au - au_s, "delta_ci95": ci_d,
                   "auroc_each_signal": {k: D.auroc(s[k], wr_d) for k in SIG}}
    lo = ci_u[0]
    out["S_H1"]["verdict"] = ("holds" if au >= HOLD_AUROC and lo is not None and lo > 0.5 else
                              "weakened" if lo is not None and lo > 0.5 else "fails")
    out["S_H1"]["combining"] = "clear" if ci_d[0] is not None and ci_d[0] > 0 else "directional" if au > au_s else "no"
    # policies with CIs
    pol = {}
    for p, e in eff.items():
        m = D.summarise(e); cov, risk = _cov_risk(e, idx)
        m["phi1_ci95"] = D._ci(e[idx].mean(1)); m["risk_ci95"] = D._ci(risk)
        m["counts"] = {k: int(v) for k, v in zip(*np.unique(acts[p], return_counts=True))}
        m["clean"] = D.summarise(eff_c[p])
        pol[p] = m
    out["policies"] = pol
    # S-H2
    e2, e2c = eff["P2_U_one_cutoff"], eff_c["P2_U_one_cutoff"]
    cov_d, _ = _cov_risk(e2, idx); cov_c, _ = _cov_risk(e2c, idx)
    dc = cov_d - cov_c
    r2 = pol["P2_U_one_cutoff"]["risk"]
    out["S_H2"] = {"risk": r2, "risk_ci95": pol["P2_U_one_cutoff"]["risk_ci95"], "safe_limit": SAFE_RISK,
                   "coverage_hard": pol["P2_U_one_cutoff"]["coverage"], "coverage_clean": pol["P2_U_one_cutoff"]["clean"]["coverage"],
                   "coverage_delta": float((e2 != 0).mean() - (e2c != 0).mean()),
                   "coverage_delta_ci95": D._ci(dc),
                   "verdict": ("answers nothing" if r2 is None else "safe" if r2 <= SAFE_RISK + 1e-12 else "unsafe")}
    out["S_H2"]["coverage_change"] = ("abstains more" if out["S_H2"]["coverage_delta_ci95"][1] < 0 else "no clear change")
    # S-H3
    g_d = eff["P2_U_one_cutoff"] - eff["P0_always_answer"]; g_c = e2c - eff_c["P0_always_answer"]
    gg = g_d - g_c
    out["S_H3"] = {"gain_hard": float(g_d.mean()), "gain_clean": float(g_c.mean()), "delta": float(gg.mean()),
                   "ci95": D._ci(gg[idx].mean(1))}
    out["S_H3"]["verdict"] = _verdict_ci(out["S_H3"]["delta"], out["S_H3"]["ci95"])
    # descriptive: three-way vs same coverage, try-again flips
    dm = eff["P3_three_way"] - eff["P2m_U_matched_coverage"]
    tried = acts["P3_three_way"] == "retry"
    out["descriptive"] = {"three_way_vs_same_coverage": {"delta": float(dm.mean()), "ci95": D._ci(dm[idx].mean(1))},
                          "retry_given": int(tried.sum()), "wrong_to_right": int((~ra[tried] & rr[tried]).sum()),
                          "right_to_wrong": int((ra[tried] & ~rr[tried]).sum()),
                          "regen_mismatch": ex.get("regen_mismatch")}
    out["_curves"] = {"U": U, "wrong": wr_d}
    return out


def overall(conds):
    real = [c for c in conds.values() if c["S_H0"]["verdict"] == "real"]
    if not real:
        return "no condition was harder than clean images; nothing to conclude"
    ok = all(c["S_H1"]["verdict"] == "holds" and c["S_H2"]["verdict"] == "safe" for c in real)
    if ok:
        return "robust: in every harder condition U still separates (S-H1 holds) and the rule stays safe (S-H2)"
    bad = [c["condition"] for c in real if not (c["S_H1"]["verdict"] == "holds" and c["S_H2"]["verdict"] == "safe")]
    return "not robust in: " + ", ".join(bad)


def _f(x, nd=3, sign=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def _ci(c, sign=False):
    return f"[{_f(c[0], sign=sign)}, {_f(c[1], sign=sign)}]"


def report_md(clean, conds, verdict):
    L = ["# K09: the combined score on hard images (pre-declared 1 Nov 2026)", "",
         f"273 Part-B questions of D02 (7B). U, t_answer {clean['t_answer']:.3f}, t_abstain {_f(clean['t_abstain'])} and the "
         f"best single signal ({clean['best']}) are D02's, learned on clean images; nothing is re-fitted.", "",
         "| Condition | error clean → hard [Δ CI] (S-H0) | AUROC U hard [CI] (clean) (S-H1) | U − best single | "
         "P2 risk [CI] (S-H2) | P2 coverage clean → hard | abstain gain hard − clean (S-H3) |", "|---|---|---|---|---|---|---|"]
    for c in conds.values():
        h0, h1, h2, h3 = c["S_H0"], c["S_H1"], c["S_H2"], c["S_H3"]
        L.append(f"| {c['condition']} | {h0['error_clean']:.3f} → {h0['error_hard']:.3f} {_ci(h0['ci95'], True)} **{h0['verdict']}** | "
                 f"{h1['auroc_U']:.3f} {_ci(h1['ci95'])} ({h1['auroc_U_clean']:.3f}) **{h1['verdict']}** | "
                 f"{_f(h1['delta_vs_single'], sign=True)} {_ci(h1['delta_ci95'], True)} {h1['combining']} | "
                 f"{_f(h2['risk'])} {_ci(h2['risk_ci95'])} **{h2['verdict']}** | {h2['coverage_clean']:.3f} → "
                 f"{h2['coverage_hard']:.3f} {_ci(h2['coverage_delta_ci95'], True)} {h2['coverage_change']} | "
                 f"{_f(h3['delta'], sign=True)} {_ci(h3['ci95'], True)} {h3['verdict']} |")
    L += ["", f"**Overall (pre-declared reading):** {verdict}.", ""]
    for c in conds.values():
        L += [f"## {c['condition']}", "", "| Policy | answered | coverage | risk [95% CI] | Phi_1 [95% CI] | clean: coverage / risk / Phi_1 |",
              "|---|---|---|---|---|---|"]
        for p, m in c["policies"].items():
            cl = m["clean"]
            L.append(f"| {p} | {m['answered']} | {m['coverage']:.3f} | {_f(m['risk'])} {_ci(m['risk_ci95'])} | "
                     f"{_f(m['phi1'], sign=True)} {_ci(m['phi1_ci95'], True)} | {cl['coverage']:.3f} / {_f(cl['risk'])} / "
                     f"{_f(cl['phi1'], sign=True)} |")
        dsc = c["descriptive"]
        L += ["", "AUROC of each signal on the hard images: " + ", ".join(f"{k} {v:.3f}" for k, v in c["S_H1"]["auroc_each_signal"].items()),
              f"Three-way vs same-coverage a0 only: {_f(dsc['three_way_vs_same_coverage']['delta'], sign=True)} "
              f"{_ci(dsc['three_way_vs_same_coverage']['ci95'], True)}; try again given {dsc['retry_given']} "
              f"(wrong→right {dsc['wrong_to_right']}, right→wrong {dsc['right_to_wrong']}); regenerated a0 ≠ stored a0: "
              f"{dsc['regen_mismatch']}; items redone in fp32: {c['fp32_items']}.", ""]
    return "\n".join(L)


def figure(clean, conds, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from decision_figures import INK, MUTED, GRID, risk_curve
    colors = {"clean": "#1f1f1e", "blur": "#2a78d6", "occlude": "#eb6834", "lowlight": "#1baf7a"}
    styles = {"clean": "-", "blur": (0, (4, 2)), "occlude": (0, (1, 1.5)), "lowlight": (0, (6, 2, 1, 2))}
    fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=200)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    series = [("clean", clean["U_B"], clean["data"].wrong[clean["B"]])] + [(k, c["_curves"]["U"], c["_curves"]["wrong"])
                                                                         for k, c in conds.items()]
    for name, U, w in series:
        cv, rk = risk_curve(U, w)
        ax.plot(cv, rk, color=colors.get(name, MUTED), lw=2, ls=styles.get(name, "-"),
                label=f"{name} (error if always answering {w.mean():.2f})")
    ax.axhline(TARGET, color=MUTED, lw=1, ls=":")
    ax.text(0.99, TARGET - 0.03, f"risk target {TARGET:.2f}", color=MUTED, fontsize=7.5, ha="right")
    ax.set_xlim(0, 1.0); ax.set_ylim(0, max(0.6, max(w.mean() for _, _, w in series) + 0.15))
    ax.set_xlabel("coverage (share of test questions answered, most certain first)", color=INK, fontsize=8.5)
    ax.set_ylabel("risk (share of given answers that are wrong)", color=INK, fontsize=8.5)
    ax.tick_params(colors=MUTED, labelsize=7.5)
    ax.set_title("K09: the combined score U (learned on clean images) on hard images", color=INK, fontsize=9.5, loc="left")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", labelcolor=INK)
    fig.tight_layout(); fig.savefig(path); fig.savefig(str(path).rsplit(".", 1)[0] + ".pdf"); plt.close(fig)


def main(argv):
    out = Path(argv[0]); out.mkdir(parents=True, exist_ok=True)
    clean = fit_clean(argv[1], argv[2])
    dirs = dict(a.split("=", 1) for a in argv[3:])
    unknown = set(dirs) - {"blur", "occlude", "lowlight"}
    assert not unknown, unknown
    conds = {}
    for cond in ("blur", "occlude", "lowlight"):
        if cond in dirs:
            c = evaluate_condition(clean, dirs[cond], cond)
            import json
            ans = list(Path(dirs[cond]).glob("*_answers.jsonl"))
            c["fp32_items"] = sum(bool(json.loads(l).get("fp32")) for l in open(ans[0])) if ans else None
            conds[cond] = c
    verdict = overall(conds)
    md = report_md(clean, conds, verdict)
    (out / "K09_report.md").write_text(md + "\n", encoding="utf-8")
    D.dump({"clean": {k: clean[k] for k in ("t_answer", "t_abstain", "best", "t_single", "items_B")},
            "conditions": {k: {kk: vv for kk, vv in c.items() if kk != "_curves"} for k, c in conds.items()},
            "overall": verdict}, out / "K09_report.json")
    figure(clean, conds, out / "K09_risk_coverage.png")
    print(md)
    print("K09_EVAL_OK")


if __name__ == "__main__":
    main(sys.argv[1:])
