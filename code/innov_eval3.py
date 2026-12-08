"""E9 (multiple-testing table), E10 (cost-versus-score picture) and the frozen-policy file for E11.
Pre-declared in docs/E_SERIES_PREDECLARATION.md (E8–E13, 4 Nov 2026).

  python code/innov_eval3.py <out_dir>
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import decision_policy as D  # noqa: E402
import innov_eval as E  # noqa: E402
import innov_eval2 as E2  # noqa: E402
import stress_eval as S  # noqa: E402

FULL, CHEAP = E.FULL, E.CHEAP
M_TESTS = 11
LEVEL = 0.05 / M_TESTS


# ----------------------------------------------------------------------------- frozen policies (E11)
def _lr_params(pipe):
    sc, lr = pipe.named_steps["standardscaler"], pipe.named_steps["logisticregression"]
    return {"mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(), "coef": lr.coef_[0].tolist(),
            "intercept": float(lr.intercept_[0])}


def apply_lr(p, X):
    z = (np.asarray(X, float) - np.array(p["mean"])) / np.array(p["scale"])
    return 1 / (1 + np.exp(-(z @ np.array(p["coef"]) + p["intercept"])))


def frozen_policies():
    clean = S.fit_clean(E.K06B, E.K07)
    d, Bt = clean["data"], clean["B"]
    w = d.wrong.astype(int)
    A = D.split_ab(w, D.SPLIT_SEED)[0]
    X = np.column_stack([d.signals[k] for k in FULL]).astype(float)
    oof = D.oof_scores(X[A], w[A], D.SPLIT_SEED)
    casc = E.cascade_once(d, D.SPLIT_SEED)
    Xc = np.column_stack([d.signals[k] for k in CHEAP]).astype(float)
    cheap = D._fit(Xc[A], w[A], D.SPLIT_SEED)
    fz = {"signals_full": FULL, "signals_cheap": CHEAP, "U": _lr_params(clean["model"]),
          "t_answer": clean["t_answer"], "t_abstain": clean["t_abstain"],
          "best_single": clean["best"], "t_single": clean["t_single"],
          "t_ltt_020": E.ltt_cutoff(oof, d.wrong[A]),
          "U_cheap": _lr_params(cheap), "cascade": {"c_lo": casc["c_lo"], "c_hi": casc["c_hi"], "t_full": casc["t_full"]},
          "source": "D02: K06b + K07, LAVE labels, Part A (seed 20261027)"}
    # self-check: the frozen formulas reproduce sklearn on Part B
    assert np.allclose(apply_lr(fz["U"], X[Bt]), clean["U_B"], atol=1e-10)
    assert np.allclose(apply_lr(fz["U_cheap"], Xc[Bt]), cheap.predict_proba(Xc[Bt])[:, 1], atol=1e-10)
    assert fz["t_answer"] == casc["t_full"]
    return fz


# ----------------------------------------------------------------------------- E9
def _adj(v):
    v = np.asarray(v, float)
    return [float(np.percentile(v, 100 * LEVEL / 2)), float(np.percentile(v, 100 * (1 - LEVEL / 2)))]


def e9():
    rows = []
    for model in ("7B", "3B"):
        d, _ = E2.load(model)
        r = E.cascade_once(d, D.SPLIT_SEED)
        diff = r["e_casc"] - r["e_full"]
        idx = D._boot_idx(len(diff))
        boot = diff[idx].mean(1)
        ci, ca = E._ci(boot), _adj(boot)
        share_ok = r["exp_share"] <= 0.60
        rows.append({"test": f"E1 cascade {model}", "bar": "lower > -0.02 (and share <= 0.60)", "delta": float(diff.mean()),
                     "ci95": ci, "ci_adj": ca, "pass95": ci[0] > -0.02 and share_ok, "pass_adj": ca[0] > -0.02 and share_ok})
        for k in FULL:
            rest = [x for x in FULL if x != k]
            U1, wB = E2.fit_scores(d, FULL); U0, _ = E2.fit_scores(d, rest)
            b = np.array([D.auroc(U1[j], wB[j]) - D.auroc(U0[j], wB[j]) for j in D._boot_idx(len(wB))])
            ci, ca = E._ci(b), _adj(b)
            rows.append({"test": f"E5 drop {k} {model}", "bar": "lower > 0", "delta": float(D.auroc(U1, wB) - D.auroc(U0, wB)),
                         "ci95": ci, "ci_adj": ca, "pass95": ci[0] > 0, "pass_adj": ca[0] > 0})
    d7, ex7 = E2.load("7B"); d3, ex3 = E2.load("3B")
    from signals import _vqa_norm
    sig = dict(d7.signals); sig["s6"] = np.array([_vqa_norm(a) != _vqa_norm(b) for a, b in zip(ex7["a0"], ex3["a0"])], float)
    from dataclasses import replace
    d = replace(d7, signals=sig)
    U1, wB = E2.fit_scores(d, FULL + ["s6"]); U0, _ = E2.fit_scores(d, FULL)
    b = np.array([D.auroc(U1[j], wB[j]) - D.auroc(U0[j], wB[j]) for j in D._boot_idx(len(wB))])
    ci, ca = E._ci(b), _adj(b)
    rows.append({"test": "E6 add model disagreement", "bar": "lower > 0", "delta": float(D.auroc(U1, wB) - D.auroc(U0, wB)),
                 "ci95": ci, "ci_adj": ca, "pass95": ci[0] > 0, "pass_adj": ca[0] > 0})
    assert len(rows) == M_TESTS
    for r in rows:
        r["survives"] = r["pass95"] == r["pass_adj"]
    return rows


# ----------------------------------------------------------------------------- E10
def e10():
    out = {}
    for model in ("7B", "3B"):
        d, _ = E2.load(model)
        r = E.cascade_once(d, D.SPLIT_SEED)
        pts = {"always answer": (1, r["e_always"].mean()), "cheap only (s1, s2)": (2, r["e_cheap"].mean()),
               "cascade": (2 + 20 * r["exp_share"], r["e_casc"].mean()), "full U (s1–s4)": (22, r["e_full"].mean())}
        # descriptive frontier: every grid pair on Part B (not a selection)
        w = d.wrong.astype(int); A, Bt = D.split_ab(w, D.SPLIT_SEED)
        Xc = np.column_stack([d.signals[k] for k in CHEAP]).astype(float)
        Xf = np.column_stack([d.signals[k] for k in FULL]).astype(float)
        UcB = D._fit(Xc[A], w[A], D.SPLIT_SEED).predict_proba(Xc[Bt])[:, 1]
        UfB = D._fit(Xf[A], w[A], D.SPLIT_SEED).predict_proba(Xf[Bt])[:, 1]
        oc = D.oof_scores(Xc[A], w[A], D.SPLIT_SEED)
        grid = np.quantile(oc, np.round(np.arange(0, 1.0001, 0.025), 3))
        rB = d.right_a0[Bt]; front = []
        for i, lo in enumerate(grid):
            for hi in grid[i:]:
                ex_ = (UcB > lo) & (UcB < hi)
                ans = (UcB <= lo) | (ex_ & (UfB <= r["t_full"]))
                front.append((2 + 20 * ex_.mean(), E.eff(ans, rB).mean()))
        front = sorted(front)
        pareto, best = [], -9
        for c, p in front:
            if p > best + 1e-12:
                pareto.append((c, p)); best = p
        out[model] = {"points": {k: [float(v[0]), float(v[1])] for k, v in pts.items()},
                      "frontier": [[float(c), float(p)] for c, p in pareto]}
    return out


def figure(r10, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"7B": "#2a78d6", "3B": "#eb6834"}
    short = {"always answer": "always answer", "cheap only (s1, s2)": "cheap only", "cascade": "cascade",
             "full U (s1–s4)": "all four signals"}
    fig, ax = plt.subplots(figsize=(7.4, 4.4), dpi=200)
    fig.patch.set_facecolor("#fcfcfb"); ax.set_facecolor("#fcfcfb")
    for m, r in r10.items():
        fr = np.array([q for q in r["frontier"] if q[1] >= 0.38])
        ax.plot(fr[:, 0], fr[:, 1], color=col[m], lw=1.0, alpha=0.35, drawstyle="steps-post")
        xs = [v[0] for v in r["points"].values()]; ys = [v[1] for v in r["points"].values()]
        ax.scatter(xs, ys, s=55, color=col[m], edgecolor="#fcfcfb", linewidth=1.5, zorder=3, label=m)
        for k, (c, p) in r["points"].items():
            ax.annotate(short[k], (c, p), textcoords="offset points", xytext=(7, 6 if m == "7B" else -12),
                        fontsize=7.5, color="#52514e", ha="left" if c < 15 else "right")
    ax.set_xlim(0, 24); ax.set_ylim(0.38, 0.54)
    ax.set_xlabel("Model passes per question (cost)", color="#52514e")
    ax.set_ylabel("Exam score Φ₁ on Part B (higher is better)", color="#52514e")
    ax.set_title("Exam score against cost per question", loc="left", fontsize=10, color="#0b0b0b")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e5e4df", lw=0.6); ax.tick_params(colors="#52514e", labelsize=8)
    ax.legend(frameon=False, fontsize=8, loc="lower right", title="model", title_fontsize=8)
    ax.text(0.01, 0.02, "faint lines: best score reachable at each cost on Part B (descriptive, not a selection)",
            transform=ax.transAxes, ha="left", fontsize=6.5, color="#8a8984")
    fig.tight_layout(); fig.savefig(path); fig.savefig(str(path).replace(".png", ".pdf")); plt.close(fig)


def report(r9, r10):
    f = E.f
    L = ["# E9–E10 results and the frozen policies for E11", "",
         f"## E9 correcting for {M_TESTS} tests (Bonferroni, adjusted level {1 - LEVEL:.2%})", "",
         "| Test | bar | difference | 95% CI | adjusted CI | passes at 95% | passes adjusted | verdict survives |",
         "|---|---|---|---|---|---|---|---|"]
    for r in r9:
        L.append(f"| {r['test']} | {r['bar']} | {f(r['delta'], True)} | [{f(r['ci95'][0], True)}, {f(r['ci95'][1], True)}] | "
                 f"[{f(r['ci_adj'][0], True)}, {f(r['ci_adj'][1], True)}] | {'yes' if r['pass95'] else 'no'} | "
                 f"{'yes' if r['pass_adj'] else 'no'} | {'yes' if r['survives'] else '**no**'} |")
    L += ["", "## E10 score against cost (Part B, LAVE labels)", "", "![](E10_cost_score.png)", "",
          "| Model | Policy | passes per question | Φ₁ |", "|---|---|---|---|"]
    for m, r in r10.items():
        for k, (c, p) in r["points"].items():
            L.append(f"| {m} | {k} | {c:.1f} | {p:+.3f} |")
    return "\n".join(L) + "\n"


def main(argv):
    out = Path(argv[0]); out.mkdir(parents=True, exist_ok=True)
    fz = frozen_policies()
    fp = out / "frozen_policies.json"
    fp.write_text(json.dumps(fz, indent=1) + "\n")
    print("frozen_policies.json sha256", hashlib.sha256(fp.read_bytes()).hexdigest())
    r9, r10 = e9(), e10()
    figure(r10, out / "E10_cost_score.png")
    (out / "E9_E10_report.md").write_text(report(r9, r10))
    D.dump({"E9": r9, "E10": r10}, out / "E9_E10_report.json")
    print((out / "E9_E10_report.md").read_text())


if __name__ == "__main__":
    main(sys.argv[1:])
