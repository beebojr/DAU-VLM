"""Analyses required by the thesis review checklist (written 2026-12-05, after all results were known).

  python code/review_analyses.py <out_dir>

Descriptive re-reading of saved outputs. Nothing is refitted and no frozen rule changes. Sections:
  A  Experiment 7 (K14) at the certified cutoff t_LTT = 0.2755, next to the plain cutoff t = 0.4114 (review item 4).
  B  Why 'retake whenever unsure' (RA) and 'cause and doubt' (RC2) give identical outcomes: D1 flag rate on U > t.
  C  The 31 blurred questions answered wrongly after the retake: error on the clean photo vs retake still damaged.
  D  Cost-aware rule vs D2: needless requests on clean images (from c_eval's saved predictions).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cause_router as CR  # noqa: E402
import decision_policy as D  # noqa: E402
import innov_eval4 as E4  # noqa: E402
import k14_eval as K  # noqa: E402

ROOT = HERE.parent
K12 = ROOT / "results/innovation/K12"
K14 = ROOT / "results/innovation/K14"


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (None, None)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(c - h), float(c + h))


def answers(path):
    return {r["item"]: r for r in map(json.loads, open(path))}


def section_a(clean, shown, retake, f1, f2, conds):
    fz = E4.frozen(); out = {}
    for name, t in (("plain", fz["t_answer"]), ("certified", fz["t_ltt_020"])):
        prim = K.evaluate(clean, shown, retake, f1, f2, t, ["blur"], label=f"clean + blur, {name} t={t:.4f}")
        pooled = K.evaluate(clean, shown, retake, f1, f2, t, conds, label=f"all conditions, {name} t={t:.4f}")
        bl = prim["per_condition"]["blur"]["RC1"]
        out[name] = {
            "t": t,
            "primary": {p: {k: prim["pooled"][p][k] for k in ("correct_per_100", "coverage", "risk", "requests_per_100")}
                        | {"risk_blur": prim["per_condition"]["blur"][p]["risk"],
                           "risk_clean": prim["per_condition"]["clean"][p]["risk"]} for p in K.POLS},
            "tests": prim["tests"],
            "rc1_blur_abs": {"risk": bl["risk"], "answered": bl["answered"], "wrong": bl["wrong"],
                             "wilson": wilson(bl["wrong"], bl["answered"])},
            "pooled": {p: {k: pooled["pooled"][p][k] for k in ("correct_per_100", "coverage", "risk", "requests_per_100")}
                       for p in K.POLS},
            "pooled_per_condition_rc1": {c: {k: pooled["per_condition"][c]["RC1"][k] for k in ("correct_per_100", "risk", "answered", "wrong")}
                                         | {"wilson": wilson(pooled["per_condition"][c]["RC1"]["wrong"], pooled["per_condition"][c]["RC1"]["answered"])}
                                         for c in ("clean", *conds)},
        }
    return out


def section_b(clean, shown, f1, t):
    out = {}
    for c in ("clean", "blur", "occlude", "lowlight"):
        U, _ = clean if c == "clean" else shown[c]
        hi = U > t
        out[c] = {"n_U_above_t": int(hi.sum()), "of_those_flagged_D1": int((hi & f1[c]).sum()),
                  "flag_rate_D1_given_U_above_t": float((hi & f1[c]).sum() / hi.sum()) if hi.any() else None,
                  "flag_rate_D1_all": float(np.mean(f1[c]))}
    return out


def section_c(clean, shown, retake, f1, t, items):
    Uc, Rc = clean; U, Rr = shown["blur"]; Ur, Rrt = retake["blur"]
    o = CR.decide(U, Rr, Ur, Rrt, f1["blur"], np.ones(len(U), bool), t)["RC1"]["outcome"]
    cw = (U <= t) & ~Rr
    wrong_after = cw & (o == -1)
    a_clean, a_blur, a_re = answers(K12 / "k12_answers.jsonl"), answers(K14 / "K14_blur_outputs/k14_blur_answers.jsonl"), \
        answers(K14 / "K14_blur05_outputs/k14_blur05_answers.jsonl")
    rows = []
    for i in np.where(wrong_after)[0]:
        it = items[i]
        rows.append({"item": it, "question": a_clean[it]["question"], "refs": a_clean[it]["refs"],
                     "clean_answer": a_clean[it]["a0"], "clean_right": bool(Rc[i]), "U_clean": float(Uc[i]),
                     "blur_answer": a_blur[it]["a0"], "retake_answer": a_re[it]["a0"], "U_retake": float(Ur[i])})
    n = len(rows); ce = sum(not r["clean_right"] for r in rows)
    # all 89 confidently wrong on the blurred image, by path
    all_wrong_after = int(wrong_after.sum())
    also_wrong_any = int((wrong_after & ~Rc).sum())
    return {"confident_wrong_blur": int(cw.sum()), "wrong_after_retake": all_wrong_after,
            "of_those_wrong_on_clean_too": ce, "of_those_right_on_clean": n - ce,
            "check_wrong_on_clean_count": also_wrong_any, "rows": rows}


def section_d():
    """Cost-aware rule (VOI) vs D2 on the clean fresh images: why VOI asks more often (review item on 36.7 vs 10.8)."""
    import c_eval as C
    fr = json.loads(C.FROZEN.read_text()); mv = fr["VOI"]
    qt = C.q_table(ROOT / "results/innovation/K15/k15_answerability.csv")
    test = C.test_set(qt, K12, K14)
    t = E4.frozen()["t_answer"]; c = fr["c_primary"]
    d = test["clean"]; X = d["X"]
    mu, sd, w = np.array(mv["mean"]), np.array(mv["scale"]), np.array(mv["coef"])
    contrib = (X - mu) / sd * w                                   # per-feature contribution to the prediction
    feats = mv["features"]; iu = [i for i, f in enumerate(feats) if f == "U" or f.startswith("s")]
    iq = [i for i, f in enumerate(feats) if f in C.Q.FEATURES]; ia = [feats.index("q")]
    ghat = C.predict(mv, X)
    # VOI asks whenever the predicted gain exceeds the request cost (c_eval.policies: "VOI": ghat > c)
    asks = ghat > c
    return {"t": t, "c": c, "intercept_equals_train_gain_mean": [mv["intercept"], fr["train_gain_mean"]],
            "n_clean": int(len(ghat)), "voi_requests_clean": int(asks.sum()),
            "voi_needless_per_100_clean": float(100 * asks.mean()), "d2_flags_per_100_clean": float(100 * d["f2"].mean()),
            "mean_contrib_quality": float(contrib[:, iq].sum(1).mean()), "mean_contrib_uncertainty": float(contrib[:, iu].sum(1).mean()),
            "mean_contrib_q": float(contrib[:, ia].sum(1).mean()),
            "sd_contrib_quality": float(contrib[:, iq].sum(1).std()), "sd_contrib_uncertainty": float(contrib[:, iu].sum(1).std()),
            "mean_U_requested": float(d["U"][asks].mean()), "mean_U_not_requested": float(d["U"][~asks].mean()),
            "share_requested_with_U_above_t": float((d["U"][asks] > t).mean()),
            "mean_ghat_clean": float(ghat.mean()), "mean_ghat_intercept_plus_quality": float(mv["intercept"] + contrib[:, iq].sum(1).mean())}


def main(argv):
    od = Path(argv[1]); od.mkdir(parents=True, exist_ok=True)
    clean, shown, retake, f1, f2, t, conds, meta = K.load(K12, K14)
    _, _, items, _ = K._frozen_U(K12)
    res = {"note": "descriptive, written 2026-12-05 after all results were known; no rule refitted",
           "A_exp7_certified": section_a(clean, shown, retake, f1, f2, conds),
           "B_flag_rate": section_b(clean, shown, f1, t),
           "C_blur_wrong_after_retake": section_c(clean, shown, retake, f1, t, items),
           "D_costaware_vs_d2": section_d()}
    (od / "review_analyses.json").write_text(json.dumps(res, indent=1, default=str))
    A = res["A_exp7_certified"]
    for k in ("plain", "certified"):
        a = A[k]; print(f"\n== {k} t={a['t']:.4f}")
        for p, m in a["primary"].items():
            print(f"  {p:7s} right {m['correct_per_100']:.1f} cov {m['coverage']:.3f} risk {m['risk']:.3f} "
                  f"blur {m['risk_blur']} clean {m['risk_clean']} req {m['requests_per_100']:.1f}")
        T = a["tests"]
        print("  H1", round(T["H1"]["delta_right_per_100"], 2), [round(x, 2) for x in T["H1"]["ci95"]], T["H1"]["verdict"])
        print("  H2", round(T["H2"]["delta"], 3), [round(x, 3) for x in T["H2"]["ci95"]], T["H2"]["verdict"])
        print("  H3", round(T["H3"]["delta"], 3), [round(x, 3) for x in T["H3"]["ci95"]], T["H3"]["verdict"], T["holm"])
        print("  RC1 blur abs", a["rc1_blur_abs"])
        print("  pooled", {p: (round(m["correct_per_100"], 1), round(m["risk"], 3)) for p, m in a["pooled"].items()})
        print("  pooled per cond RC1", a["pooled_per_condition_rc1"])
    print("\nB", json.dumps(res["B_flag_rate"], indent=1))
    C = res["C_blur_wrong_after_retake"]
    print("\nC", {k: v for k, v in C.items() if k != "rows"})
    print("\nD", json.dumps(res["D_costaware_vs_d2"], indent=1))
    print("REVIEW_ANALYSES_OK")


if __name__ == "__main__":
    main(sys.argv)
