"""Calibration (ECE) of U and of the single signals. Rules: docs/ECE_PREDECLARATION.md (written 5 Nov 2026 before any ECE).

  python code/ece_eval.py <out_dir>

Reads D02 (K06b + K07), K09 (Part B, three conditions) and K12 (fresh) from the usual project paths.
Writes ECE_report.md, ECE_report.json and ECE_reliability.png.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import decision_policy as D  # noqa: E402
import innov_eval as E  # noqa: E402
import innov_eval3 as E3  # noqa: E402
import innov_eval4 as E4  # noqa: E402
import run_decision as R  # noqa: E402

ROOT = HERE.parent
K12 = ROOT / "results/innovation/K12"
SIG4 = ["s1_wordconf", "s2_selfcheck", "s3_se_clean", "s4_vse_noisy"]


def ece(p, y, bins=10, mass=False):
    """Expected calibration error of predicted P(wrong) p against wrong labels y (0/1)."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    if mass:
        edges = np.quantile(p, np.linspace(0, 1, bins + 1)); edges[0], edges[-1] = -np.inf, np.inf
    else:
        edges = np.linspace(0, 1, bins + 1); edges[0], edges[-1] = -np.inf, np.inf
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    tot = 0.0
    for k in range(bins):
        m = b == k
        if m.any():
            tot += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(tot)


def brier(p, y):
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def platt_fit(x, y, seed=D.SPLIT_SEED):
    from sklearn.linear_model import LogisticRegression
    x = np.asarray(x, float).reshape(-1, 1); mu, sd = x.mean(), x.std() or 1.0
    m = LogisticRegression(C=1.0, max_iter=5000, random_state=seed).fit((x - mu) / sd, y)
    return lambda z: m.predict_proba((np.asarray(z, float).reshape(-1, 1) - mu) / sd)[:, 1]


def scores(s, fz, platt):
    X = np.column_stack([s[k] for k in fz["signals_full"]]).astype(float)
    out = {"U": E3.apply_lr(fz["U"], X),
           "s1 raw": 1 - np.exp(-np.asarray(s["s1_wordconf"], float)),
           "s2 raw": np.asarray(s["s2_selfcheck"], float)}
    for k in SIG4:
        out[f"{k[:2]} recal"] = platt[k](s[k])
    return out


def summarise(sc, wrong, idx, best="s3 recal"):
    y = wrong.astype(float); res = {}
    for name, p in sc.items():
        bt = np.array([ece(p[k], y[k]) for k in idx])
        res[name] = {"ece10": ece(p, y), "ece10_ci95": [float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))],
                     "ece15": ece(p, y, 15), "ece10_mass": ece(p, y, 10, True), "brier": brier(p, y),
                     "mean_pred": float(np.mean(p)), "observed": float(y.mean()), "gap": float(np.mean(p) - y.mean())}
    d = np.array([ece(sc["U"][k], y[k]) - ece(sc[best][k], y[k]) for k in idx])
    cal2 = {"delta": res["U"]["ece10"] - res[best]["ece10"],
            "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    cal2["verdict"] = "U better" if cal2["ci95"][1] < 0 else "U worse" if cal2["ci95"][0] > 0 else "no clear difference"
    return res, cal2


def reading(e):
    return "well calibrated" if e <= 0.05 else "moderately calibrated" if e <= 0.10 else "poorly calibrated"


def load_all():
    fz = E4.frozen()
    s_all, ra_all, rt, _, it = R.load_d02(E.K06B, E.K07, "lave")
    d = R.make(s_all, ra_all, rt, it, 10); w = d.wrong.astype(int)
    A, Bt = D.split_ab(w, D.SPLIT_SEED)
    platt = {k: platt_fit(np.asarray(s_all[k], float)[A], w[A]) for k in SIG4}
    sets = {"fresh (K12)": R.load_d02(K12, K12, "lave"),
            "Part B clean": ({k: np.asarray(v)[Bt] for k, v in s_all.items()}, ra_all[Bt])}
    for c in ("blur", "occlude", "lowlight"):
        s, ra, _, _, items = R.load_d02(E.K09[c], E.K09[c], "lave")
        assert items == [it[j] for j in Bt]
        sets[f"Part B {c}"] = (s, ra)
    return fz, platt, {k: (v[0], v[1]) for k, v in sets.items()}


def run(b=D.B):
    fz, platt, sets = load_all()
    out = {"bins": 10, "B": b, "sets": {}}
    for name, (s, ra) in sets.items():
        wrong = ~np.asarray(ra, bool)
        idx = D._boot_idx(len(wrong), b)
        sc = scores(s, fz, platt)
        res, cal2 = summarise(sc, wrong, idx)
        out["sets"][name] = {"n": int(len(wrong)), "scores": res, "CAL2": cal2,
                             "_U": sc["U"].tolist(), "_wrong": wrong.astype(int).tolist()}
    f = out["sets"]["fresh (K12)"]
    out["CAL1"] = {"ece10": f["scores"]["U"]["ece10"], "ci95": f["scores"]["U"]["ece10_ci95"],
                   "verdict": reading(f["scores"]["U"]["ece10"])}
    out["CAL2"] = f["CAL2"]
    return out


def report(out):
    L = ["# ECE: calibration of U and the single signals", "",
         "Rules: `docs/ECE_PREDECLARATION.md` (written before these numbers). Everything predicts P(wrong) against LAVE labels. "
         "10 equal-width bins (primary); bootstrap B = 10,000, seed 20261018.", ""]
    for name, st in out["sets"].items():
        L += [f"## {name} (n = {st['n']})", "",
              "| Score | ECE (10 bins) [95% CI] | ECE 15 bins | ECE 10 equal-mass | Brier | mean predicted − observed |",
              "|---|---|---|---|---|---|"]
        for k, r in st["scores"].items():
            L.append(f"| {k} | {r['ece10']:.3f} [{r['ece10_ci95'][0]:.3f}, {r['ece10_ci95'][1]:.3f}] | {r['ece15']:.3f} | "
                     f"{r['ece10_mass']:.3f} | {r['brier']:.3f} | {r['gap']:+.3f} |")
        L.append("")
    c1, c2 = out["CAL1"], out["CAL2"]
    L += ["## Pre-declared readings", "",
          f"- **CAL-1** ECE(U) on fresh: {c1['ece10']:.3f} [{c1['ci95'][0]:.3f}, {c1['ci95'][1]:.3f}] → **{c1['verdict']}**",
          f"- **CAL-2** ECE(U) − ECE(s3 recalibrated) on fresh: {c2['delta']:+.3f} [{c2['ci95'][0]:+.3f}, {c2['ci95'][1]:+.3f}] → **{c2['verdict']}**",
          "- **CAL-3, CAL-4:** descriptive; see the tables (raw vs recal rows; Part B blur/occlude/lowlight)."]
    return "\n".join(L)


def figure(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 5.0), dpi=150)
    ax.plot([0, 1], [0, 1], color="#8A94A3", lw=1, ls="--", label="perfect calibration")
    for name, col in (("fresh (K12)", "#1F5FA8"), ("Part B blur", "#C8641E")):
        p, y = np.array(out["sets"][name]["_U"]), np.array(out["sets"][name]["_wrong"])
        b = np.clip((p * 10).astype(int), 0, 9)
        xs = [p[b == k].mean() for k in range(10) if (b == k).sum() >= 5]
        ys = [y[b == k].mean() for k in range(10) if (b == k).sum() >= 5]
        ax.plot(xs, ys, "o-", color=col, label=f"U, {name}")
    ax.set_xlabel("predicted P(wrong) from U"); ax.set_ylabel("observed wrong share")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(frameon=False, fontsize=8)
    ax.set_title("Reliability of U (bins with ≥ 5 questions)", fontsize=10)
    fig.tight_layout(); fig.savefig(path)


def main(argv):
    od = Path(argv[1]); od.mkdir(parents=True, exist_ok=True)
    out = run()
    figure(out, od / "ECE_reliability.png")
    slim = {k: v for k, v in out.items() if k != "sets"}
    slim["sets"] = {n: {k: v for k, v in s.items() if not k.startswith("_")} for n, s in out["sets"].items()}
    (od / "ECE_report.json").write_text(json.dumps(slim, indent=2))
    (od / "ECE_report.md").write_text(report(out))
    print(report(out))


if __name__ == "__main__":
    main(sys.argv)
