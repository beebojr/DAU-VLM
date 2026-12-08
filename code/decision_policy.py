"""Decision experiments D01-D03: answer, try again, or abstain (docs/DECISION_PILOT_PREDECLARATION.md, frozen 28 Oct 2026).

Per question we have: uncertainty signals (higher = more likely wrong), whether the greedy answer a0 is right, and a
"try again" candidate = the majority answer of the 10 clean-image samples (with whether that candidate is right).

Procedure (one run = one split):
  1. Stratified split by right/wrong into Part A (learn) and Part B (test), seed 20261027.
  2. U = logistic regression (standardised inputs, C = 1) on Part A; cutoffs on Part A use 5-fold out-of-fold U.
  3. t_answer = highest cutoff whose answered set has risk <= target (target 0.20 primary).
     t_abstain = the Part-A percentile of U (above t_answer, or +inf) that maximises Phi_1 of the 3-way policy.
  4. Policies on Part B: P0 always answer; P1 one cutoff on the best single signal (Part-A AUROC); P2 one cutoff on U;
     P3 answer / try again / abstain on U.
  5. Report coverage, risk, Phi_1 = (right - wrong) / N, paired bootstrap CIs (B = 10,000, seed 20261018), and the
     try-again flips with an exact McNemar test.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

SPLIT_SEED = 20261027
BOOT_SEED = 20261018
B = 10_000
TARGETS = (0.10, 0.20, 0.30)
PRIMARY_TARGET = 0.20
N_FOLDS = 5
C_REG = 1.0


# ----------------------------------------------------------------------------- try-again candidate
def majority(samples, norm, m=10, min_agree=5):
    """Most common normalised answer among the first m samples.

    Empty answers never win; ties go to the group whose first member comes earliest. Returns
    (raw answer = first raw string of the winning group, its count, accepted = count >= min_agree).
    """
    s = list(samples)[:m]
    keys = [norm(x) for x in s]
    counts = Counter(k for k in keys if k)
    if not counts:
        return "", 0, False
    first = {}
    for i, k in enumerate(keys):
        if k and k not in first:
            first[k] = i
    best = max(counts, key=lambda k: (counts[k], -first[k]))
    return s[first[best]], counts[best], counts[best] >= min_agree


# ----------------------------------------------------------------------------- metrics
def auroc(scores, wrong):
    """AUROC with wrong = positive class; ties count half. NaN if only one class."""
    s = np.asarray(scores, float); y = np.asarray(wrong, bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    from scipy.stats import rankdata
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def outcome_effects(action, right_a0, right_retry):
    """Per-item effect for Phi_1: +1 right answer, -1 wrong answer, 0 abstain.

    action: array of 'answer' | 'retry' | 'abstain' ('retry' = the accepted try-again answer is given).
    """
    a = np.asarray(action)
    e = np.zeros(len(a))
    e[a == "answer"] = np.where(np.asarray(right_a0)[a == "answer"], 1.0, -1.0)
    e[a == "retry"] = np.where(np.asarray(right_retry)[a == "retry"], 1.0, -1.0)
    return e


def summarise(effects):
    e = np.asarray(effects)
    n = len(e); answered = int((e != 0).sum()); right = int((e > 0).sum()); wrong = int((e < 0).sum())
    return {"n": n, "answered": answered, "coverage": answered / n if n else float("nan"),
            "risk": (wrong / answered) if answered else None, "phi1": (right - wrong) / n if n else float("nan"),
            "right": right, "wrong": wrong}


# ----------------------------------------------------------------------------- cutoffs
def choose_t_answer(scores, wrong, target):
    """Highest cutoff t such that the items with score <= t have risk <= target; -inf if none qualifies."""
    s = np.asarray(scores, float); w = np.asarray(wrong, bool)
    order = np.argsort(s, kind="mergesort")
    s_sorted, w_sorted = s[order], w[order]
    cum_wrong = np.cumsum(w_sorted)
    best = -math.inf
    for j in range(len(s_sorted)):
        if j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[j]:
            continue                                     # a cutoff includes all ties
        if cum_wrong[j] / (j + 1) <= target + 1e-12:
            best = float(s_sorted[j])
    return best


def actions(scores, t_answer, t_abstain, retry_ok):
    """answer if U <= t_answer; abstain if U >= t_abstain; otherwise retry (given only if the vote accepted it)."""
    s = np.asarray(scores, float); ok = np.asarray(retry_ok, bool)
    out = np.full(len(s), "abstain", dtype=object)
    out[s <= t_answer] = "answer"
    band = (s > t_answer) & (s < t_abstain)
    out[band & ok] = "retry"
    return out


def choose_t_abstain(scores, t_answer, right_a0, right_retry, retry_ok):
    """t_abstain from {Part-A percentiles 1..100 of U above t_answer} U {+inf}, maximising Phi_1 (ties -> smallest)."""
    s = np.asarray(scores, float)
    grid = sorted({float(v) for v in np.percentile(s, np.arange(1, 101)) if v > t_answer} | {math.inf})
    best_t, best_phi = None, -math.inf
    for t in grid:
        phi = summarise(outcome_effects(actions(s, t_answer, t, retry_ok), right_a0, right_retry))["phi1"]
        if phi > best_phi + 1e-12:
            best_t, best_phi = t, phi
    return best_t


# ----------------------------------------------------------------------------- the combined score U
def _fit(X, y, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C_REG, max_iter=1000, random_state=seed)).fit(X, y)


def oof_scores(X, y, seed):
    from sklearn.model_selection import StratifiedKFold
    out = np.zeros(len(y))
    for tr, te in StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed).split(X, y):
        out[te] = _fit(X[tr], y[tr], seed).predict_proba(X[te])[:, 1]
    return out


def split_ab(wrong, seed):
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(wrong))
    a, b = train_test_split(idx, test_size=0.5, stratify=np.asarray(wrong, int), random_state=seed)
    return np.sort(a), np.sort(b)


# ----------------------------------------------------------------------------- one experiment
@dataclass
class Data:
    """Everything the procedure needs, one entry per question (same order everywhere)."""
    items: list
    signals: dict            # name -> array (higher = more likely wrong)
    right_a0: np.ndarray     # bool
    right_retry: np.ndarray  # bool (meaningless where retry_ok is False)
    retry_ok: np.ndarray     # bool: the vote reached min_agree
    meta: dict = field(default_factory=dict)

    @property
    def wrong(self):
        return ~self.right_a0


def run_once(d: Data, signal_names, target=PRIMARY_TARGET, seed=SPLIT_SEED):
    """One split -> per-policy actions on Part B, plus the fitted choices. No bootstrap."""
    w = d.wrong.astype(int)
    A, Bt = split_ab(w, seed)
    X = np.column_stack([d.signals[k] for k in signal_names]).astype(float)
    # P1: best single signal by Part-A AUROC
    au_a = {k: auroc(d.signals[k][A], w[A]) for k in signal_names}
    best = max(au_a, key=lambda k: au_a[k])
    t1 = choose_t_answer(d.signals[best][A], w[A], target)
    # U
    oof = oof_scores(X[A], w[A], seed)
    U_B = _fit(X[A], w[A], seed).predict_proba(X[Bt])[:, 1]
    t_ans = choose_t_answer(oof, w[A], target)
    t_abs = choose_t_abstain(oof, t_ans, d.right_a0[A], d.right_retry[A], d.retry_ok[A])
    acts = {
        "P0_always_answer": np.full(len(Bt), "answer", dtype=object),
        "P1_best_single": np.where(d.signals[best][Bt] <= t1, "answer", "abstain").astype(object),
        "P2_U_one_cutoff": np.where(U_B <= t_ans, "answer", "abstain").astype(object),
        "P3_three_way": actions(U_B, t_ans, t_abs, d.retry_ok[Bt]),
    }
    # P2m (fair comparison, added 28 Oct after D01): as many answers as P3 gives, all with a0, on the lowest U.
    k = int((acts["P3_three_way"] != "abstain").sum())
    act_m = np.full(len(Bt), "abstain", dtype=object); act_m[np.argsort(U_B, kind="mergesort")[:k]] = "answer"
    acts["P2m_U_matched_coverage"] = act_m
    eff = {p: outcome_effects(a, d.right_a0[Bt], d.right_retry[Bt]) for p, a in acts.items()}
    return {"A": A, "B": Bt, "best_single": best, "auroc_partA": au_a, "t_single": t1, "t_answer": t_ans,
            "t_abstain": t_abs, "U_B": U_B, "actions": acts, "effects": eff}


def _boot_idx(n, b=B, seed=BOOT_SEED):
    return np.random.default_rng(seed).integers(0, n, size=(b, n))


def _ci(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [None, None]


def mcnemar_exact(b, c):
    from scipy.stats import binomtest
    return float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0


def evaluate(d: Data, signal_names, target=PRIMARY_TARGET, seed=SPLIT_SEED, b=B):
    r = run_once(d, signal_names, target, seed)
    Bt = r["B"]; wB = d.wrong[Bt]
    idx = _boot_idx(len(Bt), b)
    pol = {}
    for p, e in r["effects"].items():
        m = summarise(e)
        m["phi1_ci95"] = _ci(e[idx].mean(axis=1))
        ans = (e != 0)[idx]; wr = (e < 0)[idx]
        with np.errstate(invalid="ignore", divide="ignore"):
            m["risk_ci95"] = _ci(wr.sum(1) / ans.sum(1))
        m["counts"] = dict(Counter(r["actions"][p]))
        pol[p] = m
    diffs = {}
    for a, c in (("P3_three_way", "P1_best_single"), ("P3_three_way", "P2_U_one_cutoff"),
                 ("P2_U_one_cutoff", "P1_best_single"), ("P3_three_way", "P2m_U_matched_coverage")):
        per = r["effects"][a] - r["effects"][c]
        diffs[f"{a} - {c}"] = {"delta": float(per.mean()), "ci95": _ci(per[idx].mean(axis=1))}
    # D-H1: AUROC(U) vs best single signal on Part B
    sB = d.signals[r["best_single"]][Bt]
    au_U, au_s = auroc(r["U_B"], wB), auroc(sB, wB)
    boot = [auroc(r["U_B"][k], wB[k]) - auroc(sB[k], wB[k]) for k in idx]
    h1 = {"auroc_U": au_U, "auroc_best_single": au_s, "delta": au_U - au_s, "ci95": _ci(boot)}
    # D-H3: flips among questions that were tried again and answered
    tried = r["actions"]["P3_three_way"] == "retry"
    ra0, rre = d.right_a0[Bt][tried], d.right_retry[Bt][tried]
    w2r, r2w = int((~ra0 & rre).sum()), int((ra0 & ~rre).sum())
    band = (r["U_B"] > r["t_answer"]) & (r["U_B"] < r["t_abstain"])
    h3 = {"in_band": int(band.sum()), "retry_given": int(tried.sum()), "vote_failed_abstain": int((band & ~tried).sum()),
          "wrong_to_right": w2r, "right_to_wrong": r2w, "same_right": int((ra0 & rre).sum()),
          "same_wrong": int((~ra0 & ~rre).sum()), "mcnemar_p": mcnemar_exact(w2r, r2w)}
    # D-H2b (fair version, added 28 Oct after D01): the same number of answers as P3, all with a0, on the k lowest U.
    h2b = {**diffs["P3_three_way - P2m_U_matched_coverage"], "k": pol["P3_three_way"]["answered"]}
    h2b["verdict"] = ("supported" if h2b["ci95"][0] is not None and h2b["ci95"][0] > 0 else
                      "directional" if h2b["delta"] > 0 else "not supported")
    d2 = diffs["P3_three_way - P1_best_single"]
    h2 = ("supported" if d2["ci95"][0] is not None and d2["ci95"][0] > 0 else
          "directional" if d2["delta"] > 0 else "not supported")
    return {"n": len(d.items), "n_A": len(r["A"]), "n_B": len(Bt), "error_rate": float(d.wrong.mean()),
            "target": target, "signals": list(signal_names), "best_single": r["best_single"],
            "auroc_partA": r["auroc_partA"], "t_single": r["t_single"], "t_answer": r["t_answer"],
            "t_abstain": r["t_abstain"], "policies": pol, "diffs": diffs,
            "D_H1": {**h1, "verdict": "supported" if h1["delta"] > 0 else "not supported"},
            "D_H2": {**d2, "verdict": h2}, "D_H2b": h2b, "D_H3": {**h3, "verdict": "supported" if w2r > r2w else "not supported"},
            "meta": d.meta}


def repeated_splits(d: Data, signal_names, seeds=range(1, 201), target=PRIMARY_TARGET):
    """Secondary (d): the whole procedure over many splits; no bootstrap."""
    rows = []
    for s in seeds:
        r = run_once(d, signal_names, target, s)
        ph = {p: summarise(e)["phi1"] for p, e in r["effects"].items()}
        rows.append({"seed": s, **ph, "d31": ph["P3_three_way"] - ph["P1_best_single"],
                     "d32": ph["P3_three_way"] - ph["P2_U_one_cutoff"],
                     "d3m": ph["P3_three_way"] - ph["P2m_U_matched_coverage"]})
    out = {"n_splits": len(rows), "rows": rows}
    for k in ("d31", "d32", "d3m"):
        v = np.array([x[k] for x in rows])
        out.update({f"{k}_mean": float(v.mean()), f"{k}_p2_5": float(np.percentile(v, 2.5)),
                    f"{k}_p97_5": float(np.percentile(v, 97.5)), f"{k}_share_positive": float((v > 0).mean())})
    return out


# ----------------------------------------------------------------------------- report
def _f(x, nd=3, sign=False):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    if isinstance(x, float) and math.isinf(x):
        return "+inf" if x > 0 else "-inf"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def report_md(title, ev):
    L = [f"## {title}", "",
         f"Questions {ev['n']} (Part A {ev['n_A']} learn, Part B {ev['n_B']} test) | error rate of a0 "
         f"{ev['error_rate']:.3f} | risk target {ev['target']:.2f} | signals {', '.join(ev['signals'])}",
         f"Best single signal on Part A: **{ev['best_single']}** (Part-A AUROCs: "
         + ", ".join(f"{k} {v:.3f}" for k, v in ev["auroc_partA"].items()) + ")",
         f"Cutoffs (from Part A): single {_f(ev['t_single'])} | t_answer {_f(ev['t_answer'])} | "
         f"t_abstain {_f(ev['t_abstain'])}", "",
         "| Policy (Part B) | answered | coverage | risk [95% CI] | Phi_1 [95% CI] | actions |",
         "|---|---|---|---|---|---|"]
    for p, m in ev["policies"].items():
        L.append(f"| {p} | {m['answered']} | {m['coverage']:.3f} | {_f(m['risk'])} [{_f(m['risk_ci95'][0])}, "
                 f"{_f(m['risk_ci95'][1])}] | {_f(m['phi1'], sign=True)} [{_f(m['phi1_ci95'][0], sign=True)}, "
                 f"{_f(m['phi1_ci95'][1], sign=True)}] | {m['counts']} |")
    L += ["", "| Difference in Phi_1 (Part B) | delta | 95% CI |", "|---|---|---|"]
    for k, v in ev["diffs"].items():
        L.append(f"| {k} | {_f(v['delta'], sign=True)} | [{_f(v['ci95'][0], sign=True)}, {_f(v['ci95'][1], sign=True)}] |")
    h1, h2, h3 = ev["D_H1"], ev["D_H2"], ev["D_H3"]
    L += ["",
          f"- **D-H1 combining helps:** AUROC(U) {h1['auroc_U']:.3f} vs best single {h1['auroc_best_single']:.3f} "
          f"(delta {_f(h1['delta'], sign=True)}, CI [{_f(h1['ci95'][0], sign=True)}, {_f(h1['ci95'][1], sign=True)}]) "
          f"→ {h1['verdict']}",
          f"- **D-H2 three outcomes beat one cutoff:** Phi_1(P3) - Phi_1(P1) {_f(h2['delta'], sign=True)} "
          f"[{_f(h2['ci95'][0], sign=True)}, {_f(h2['ci95'][1], sign=True)}] → {h2['verdict']}",
          f"- **D-H2b same coverage (fair test):** Phi_1(P3) - Phi_1(P2m, a0 on the {ev['D_H2b']['k']} lowest-U "
          f"questions) {_f(ev['D_H2b']['delta'], sign=True)} [{_f(ev['D_H2b']['ci95'][0], sign=True)}, "
          f"{_f(ev['D_H2b']['ci95'][1], sign=True)}] → {ev['D_H2b']['verdict']}",
          f"- **D-H3 trying again fixes answers:** in the try-again band {h3['in_band']}; retry given {h3['retry_given']}"
          f" (vote failed → abstain {h3['vote_failed_abstain']}); wrong→right {h3['wrong_to_right']}, right→wrong "
          f"{h3['right_to_wrong']}, still right {h3['same_right']}, still wrong {h3['same_wrong']}; exact McNemar p = "
          f"{h3['mcnemar_p']:.3f} → {h3['verdict']}", ""]
    return "\n".join(L)


def dump(obj, path):
    def conv(o):
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, np.ndarray): return o.tolist()
        if isinstance(o, float) and math.isinf(o): return "inf" if o > 0 else "-inf"
        raise TypeError(type(o))
    def clean(x):
        if isinstance(x, dict): return {k: clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)): return [clean(v) for v in x]
        if isinstance(x, float) and math.isinf(x): return "inf" if x > 0 else "-inf"
        return x
    with open(path, "w") as fh:
        json.dump(clean(obj), fh, indent=1, default=conv)
