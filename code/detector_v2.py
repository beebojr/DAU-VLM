"""D2: a stricter damage detector (rules: docs/A2_DETECTOR_PREDECLARATION.md, written before any A2 number).

Binary clean-vs-damaged logistic regression with balanced classes. Flags when P(damaged) >= tau, where tau caps the
out-of-fold false-flag rate on clean Part A pictures at 10%. Also holds request_counts(), shared with k14_eval.
"""
from __future__ import annotations

import json

import numpy as np

SEED = 20261027
CAP = 0.10


def _fit(X, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)).fit(X, y)


def fit_d2(X, damaged, groups, cap=CAP, seed=SEED, folds=5):
    """X: features (rows = picture versions); damaged: 0/1; groups: question id per row.

    Returns a frozen dict (scaler, coefficients, tau). tau = (1 - cap) quantile of out-of-fold P(damaged) on clean rows.
    """
    from sklearn.model_selection import KFold
    X = np.asarray(X, float); y = np.asarray(damaged, int); g = np.asarray(groups)
    uq = np.unique(g)
    oof = np.full(len(y), np.nan)
    for tr_q, te_q in KFold(folds, shuffle=True, random_state=seed).split(uq):
        tr, te = np.isin(g, uq[tr_q]), np.isin(g, uq[te_q])
        oof[te] = _fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    tau = float(np.quantile(oof[y == 0], 1 - cap))
    m = _fit(X, y)
    sc, lr = m.steps[0][1], m.steps[1][1]
    return {"kind": "D2 binary clean-vs-damaged, balanced", "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
            "coef": lr.coef_.ravel().tolist(), "intercept": float(lr.intercept_[0]), "tau": tau, "cap": cap,
            "oof_clean_flag_rate": float((oof[y == 0] >= tau).mean()),
            "oof_damaged_flag_rate": float((oof[y == 1] >= tau).mean())}


def p_damaged(fz, X):
    z = (np.asarray(X, float) - np.array(fz["mean"])) / np.array(fz["scale"])
    return 1 / (1 + np.exp(-(z @ np.array(fz["coef"]) + fz["intercept"])))


def flags(fz, X):
    return p_damaged(fz, X) >= fz["tau"]


def save(fz, path):
    with open(path, "w") as f:
        json.dump(fz, f, indent=2)


def request_counts(outcome, request, baseline):
    """Useful / harmful / neutral requests against a baseline outcome on the same case (+1 right, -1 wrong, 0 abstain)."""
    o, b, r = np.asarray(outcome), np.asarray(baseline), np.asarray(request, bool)
    n_r = int(r.sum())
    useful = int(((o > b) & r).sum()); harmful = int(((o < b) & r).sum())
    return {"requests": n_r, "useful": useful, "harmful": harmful, "neutral": n_r - useful - harmful,
            "useful_per_request": useful / n_r if n_r else None}
