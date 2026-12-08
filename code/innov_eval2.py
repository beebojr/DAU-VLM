"""E5-E7 (pre-declared in docs/E_SERIES_PREDECLARATION.md, 4 Nov 2026): signal ablation, two-model disagreement,
label robustness. Computer-only, on saved data.

  python code/innov_eval2.py <out_dir>
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import decision_policy as D  # noqa: E402
import innov_eval as E  # noqa: E402
import run_decision as R  # noqa: E402
from signals import _vqa_norm  # noqa: E402

FULL = R.SIG4


def load(model, labels="lave"):
    if model == "7B":
        s, ra, rt, ex, it = R.load_d02(E.K06B, E.K07, labels)
    else:
        s, ra, rt, ex, it = R.load_d02(E.K08, E.K08, labels)
    return R.make(s, ra, rt, it, 10), ex


def fit_scores(d, names, seed=D.SPLIT_SEED):
    w = d.wrong.astype(int)
    A, Bt = D.split_ab(w, seed)
    X = np.column_stack([d.signals[k] for k in names]).astype(float)
    U = D._fit(X[A], w[A], seed).predict_proba(X[Bt])[:, 1]
    return U, d.wrong[Bt]


def auroc_diff(d, with_names, without_names, seed=D.SPLIT_SEED, b=D.B):
    """AUROC(with) - AUROC(without) on Part B, paired bootstrap."""
    U1, wB = fit_scores(d, with_names, seed)
    U0, _ = fit_scores(d, without_names, seed)
    idx = D._boot_idx(len(wB), b)
    boot = np.array([D.auroc(U1[k], wB[k]) - D.auroc(U0[k], wB[k]) for k in idx])
    ci = E._ci(boot)
    return {"auroc_with": D.auroc(U1, wB), "auroc_without": D.auroc(U0, wB),
            "delta": D.auroc(U1, wB) - D.auroc(U0, wB), "ci95": ci}


def resplit_mean(d, with_names, without_names):
    v = []
    for s in E.SEEDS:
        U1, wB = fit_scores(d, with_names, s); U0, _ = fit_scores(d, without_names, s)
        v.append(D.auroc(U1, wB) - D.auroc(U0, wB))
    return float(np.mean(v))


# ----------------------------------------------------------------------------- E5
def e5():
    out = {}
    for model in ("7B", "3B"):
        d, _ = load(model)
        res = {"single": {}, "drop": {}}
        for k in FULL:
            U, wB = fit_scores(d, [k]); res["single"][k] = D.auroc(U, wB)
            rest = [x for x in FULL if x != k]
            r = auroc_diff(d, FULL, rest)
            r["verdict"] = "earns its place" if r["ci95"][0] > 0 else "not needed"
            r["resplit_mean_delta"] = resplit_mean(d, FULL, rest)
            res["drop"][k] = r
        res["auroc_full"] = fit_scores(d, FULL)[0]
        res["auroc_full"] = D.auroc(*fit_scores(d, FULL))
        out[model] = res
    return out


# ----------------------------------------------------------------------------- E6
def e6():
    d7, ex7 = load("7B"); d3, ex3 = load("3B")
    assert d7.items == d3.items
    dis = np.array([_vqa_norm(a) != _vqa_norm(b) for a, b in zip(ex7["a0"], ex3["a0"])], float)
    sig = dict(d7.signals)
    sig["s6_model_disagree"] = dis
    sig["s7_3B_wordconf"] = d3.signals["s1_wordconf"]
    sig["s8_3B_selfcheck"] = d3.signals["s2_selfcheck"]
    d = replace(d7, signals=sig)
    base = FULL
    res = {"share_disagree": float(dis.mean()),
           "agree_error": float(d7.wrong[dis == 0].mean()), "disagree_error": float(d7.wrong[dis == 1].mean()),
           "auroc_s6_alone": D.auroc(*fit_scores(d, ["s6_model_disagree"]))}
    variants = {"U4 + s6": base + ["s6_model_disagree"],
                "U4 + 3B s1, s2": base + ["s7_3B_wordconf", "s8_3B_selfcheck"],
                "U4 + s6 + 3B s1, s2": base + ["s6_model_disagree", "s7_3B_wordconf", "s8_3B_selfcheck"]}
    res["variants"] = {}
    for name, names in variants.items():
        r = auroc_diff(d, names, base); r["resplit_mean_delta"] = resplit_mean(d, names, base)
        res["variants"][name] = r
    p = res["variants"]["U4 + s6"]
    res["E6_H1"] = ("supported" if p["ci95"][0] > 0 else "directional" if p["delta"] > 0 else "not supported")
    return res


# ----------------------------------------------------------------------------- E7
def _step(v):
    return {"supported": 2, "directional": 1, "not supported": 0}[v]


def e7(lave_e1):
    out = {"error_rate": {}, "E1": {}, "E2": {}}
    for model in ("7B", "3B"):
        d, _ = load(model, "vqa")
        out["error_rate"][model] = float(d.wrong.mean())
        r = E.e1(d, f"{model} (VQA labels)")
        out["E1"][model] = r
        gap = _step(r["verdict"]) - _step(lave_e1[model]["verdict"])
        r["E7_H1"] = "survives" if gap == 0 else "weakens" if gap == -1 else "does not survive" if gap < -1 else "stronger"
    d7, _ = load("7B", "vqa")
    for a in (0.20, 0.30, 0.40):
        E.ALPHA = a
        w = d7.wrong.astype(int); X = np.column_stack([d7.signals[k] for k in FULL]).astype(float)
        plain_ok, ltt_ok, cov_p, cov_l, rk_l = [], [], [], [], []
        for s in E.SEEDS:
            A, Bt = D.split_ab(w, s)
            oof = D.oof_scores(X[A], w[A], s); UB = D._fit(X[A], w[A], s).predict_proba(X[Bt])[:, 1]
            tp, tl = D.choose_t_answer(oof, w[A], a), E.ltt_cutoff(oof, w[A].astype(bool), alpha=a)
            rp, cp, _ = E.risk_cov(UB, d7.wrong[Bt], tp); rl, cl, _ = E.risk_cov(UB, d7.wrong[Bt], tl)
            plain_ok.append(rp <= a + 1e-12); ltt_ok.append(rl <= a + 1e-12)
            cov_p.append(cp); cov_l.append(cl); rk_l.append(rl)
        share = float(np.mean(ltt_ok))
        out["E2"][f"{a:.2f}"] = {"plain_share": float(np.mean(plain_ok)), "ltt_share": share,
                                 "plain_cov": float(np.mean(cov_p)), "ltt_cov": float(np.mean(cov_l)),
                                 "ltt_risk_mean": float(np.mean(rk_l)),
                                 "no_cutoff_share": float(np.mean([c == 0 for c in cov_l])),
                                 "verdict": ("no guaranteed cutoff exists at this limit" if np.mean([c == 0 for c in cov_l]) > 0.5
                                             else "supported" if share >= 0.90 else "not supported")}
    E.ALPHA = 0.20
    return out


# ----------------------------------------------------------------------------- report
def f(x, sign=False, nd=3):
    return E.f(x, sign, nd)


def report(r5, r6, r7):
    L = ["# E5–E7 results (signal ablation, two-model disagreement, label robustness)", "",
         "Rules: `docs/E_SERIES_PREDECLARATION.md` (E5–E7 written 4 Nov before any of these numbers).", "",
         "## E5 which signal earns its place? (AUROC on Part B; paired bootstrap)", ""]
    for m, r in r5.items():
        L += [f"**{m}.** All four signals: AUROC {f(r['auroc_full'])}. Each signal alone: "
              + ", ".join(f"{k} {f(v)}" for k, v in r["single"].items()) + ".", "",
              "| Signal dropped | AUROC with all four | AUROC without it | Difference [95% CI] | Verdict | 200-split mean |",
              "|---|---|---|---|---|---|"]
        for k, v in r["drop"].items():
            L.append(f"| {k} | {f(v['auroc_with'])} | {f(v['auroc_without'])} | {f(v['delta'], True)} "
                     f"[{f(v['ci95'][0], True)}, {f(v['ci95'][1], True)}] | **{v['verdict']}** | {f(v['resplit_mean_delta'], True)} |")
        L.append("")
    L += ["## E6 does disagreement between the 3B and 7B help?", "",
          f"The two models give different first answers on **{r6['share_disagree']:.1%}** of the 545 questions. The 7B is wrong on "
          f"**{r6['agree_error']:.1%}** of the questions where they agree and **{r6['disagree_error']:.1%}** where they disagree. "
          f"s6 alone (as a score): AUROC {f(r6['auroc_s6_alone'])}.", "",
          "| Variant | AUROC | AUROC of D02's U | Difference [95% CI] | 200-split mean |", "|---|---|---|---|---|"]
    for k, v in r6["variants"].items():
        L.append(f"| {k} | {f(v['auroc_with'])} | {f(v['auroc_without'])} | {f(v['delta'], True)} "
                 f"[{f(v['ci95'][0], True)}, {f(v['ci95'][1], True)}] | {f(v['resplit_mean_delta'], True)} |")
    L += ["", f"**E6-H1 {r6['E6_H1']}.** Cost: one extra 3B pass per question.", "",
          "## E7 do E1 and E2 survive a different way of marking? (VQA exact-match style labels)", "",
          f"Error rate of the first answer under these labels: 7B {r7['error_rate']['7B']:.3f}, 3B {r7['error_rate']['3B']:.3f} "
          "(under LAVE: 0.253 and 0.292).", ""]
    for m, r in r7["E1"].items():
        L += [f"**E1 cascade, {m}:** Phi_1 difference vs full U {f(r['delta_phi1'], True)} [{f(r['delta_ci95'][0], True)}, "
              f"{f(r['delta_ci95'][1], True)}]; expensive share {r['expensive_share']:.1%}; compute saving {r['saving_vs_full']:.0%}; "
              f"verdict **{r['verdict']}** → **E7-H1 {r['E7_H1']}**.", ""]
    L += ["**E2 guaranteed cutoff, 7B, VQA labels (200 re-splits):**", "",
          "| Risk limit | plain cutoff keeps it | guaranteed cutoff keeps it | mean coverage plain / guaranteed | share of splits with no cutoff | Verdict |",
          "|---|---|---|---|---|---|"]
    for a, v in r7["E2"].items():
        L.append(f"| {a} | {v['plain_share']:.0%} | {v['ltt_share']:.0%} | {f(v['plain_cov'])} / {f(v['ltt_cov'])} | "
                 f"{v['no_cutoff_share']:.0%} | **{v['verdict']}** |")
    return "\n".join(L) + "\n"


def main(argv):
    out = Path(argv[0]); out.mkdir(parents=True, exist_ok=True)
    d7, _ = load("7B"); d3, _ = load("3B")
    lave_e1 = {"7B": E.e1(d7, "7B"), "3B": E.e1(d3, "3B")}
    r5, r6, r7 = e5(), e6(), e7(lave_e1)
    (out / "E5_E7_report.md").write_text(report(r5, r6, r7))
    D.dump({"E5": r5, "E6": r6, "E7": r7}, out / "E5_E7_report.json")
    print((out / "E5_E7_report.md").read_text())


if __name__ == "__main__":
    main(sys.argv[1:])
