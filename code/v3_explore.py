"""V3 exploration on TRAIN only (K21 TRAIN-K20 + TRAIN-new). No TEST file is read.
Step 1 caches the out-of-fold layer logits (expensive); step 2 tries cheap stacker features and decision policies,
with the cutoff certified on half of the TRAIN questions and read on the other half (20 random halvings).
  python code/v3_explore.py
"""
import json
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import binom
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.simplefilter("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import k21_eval as E  # noqa: E402

OUT = E.INNOV / "V3_explore"
OUT.mkdir(exist_ok=True)
t0 = time.time()
R = E.INNOV / "K21_outputs"
parts = {p: E.load_part(R / p) for p in ("train_k20set", "train_new")}
rows = E.K20E.load(E.INNOV / "K20_outputs")[0]
stored = {r["key"]: r["lab"] for r in rows if r["lab"] is not None}
T, J = E.build(parts, stored)
for p in parts.values():
    p["hid"].clear()
W = T["wrong"].astype(int)
groups = np.array(T["group"])
n = len(W)
print("loaded", n, f"{time.time() - t0:.0f}s", flush=True)

cache = OUT / "oof_layers.npz"
if cache.exists():
    z = np.load(cache); oof_l = z["oof_l"]
else:
    folds = E._folds(W, groups)
    oof_l = np.zeros((n, 3))
    for li in range(3):
        X = T["H"][:, li, :].astype(np.float32)
        for a, b in folds:
            oof_l[b, li] = E.E19.pipe(E.C_PROBE, X.shape[1], len(a)).fit(X[a], W[a]).decision_function(X[b])
        del X
        print("layer", E.LAYERS[li], f"{time.time() - t0:.0f}s", flush=True)
    np.savez(cache, oof_l=oof_l)
folds = E._folds(W, groups)


def norm(a):
    a = re.sub(r"[^a-z0-9 ]", " ", (a or "").lower()); a = re.sub(r"\b(a|an|the)\b", " ", a)
    return " ".join(a.split())


# consistency features from the stored samples (no new model calls)
vote, ncand, isfirst, s1rel, nans, agree_first = (np.zeros(n) for _ in range(6))
for k, idx in J["cands"].items():
    j = J["jobs"][k]
    answers = [norm(j.get("a0"))] + [norm(s) for s in j.get("samples", [])]
    answers = [a for a in answers if a]
    s1s = T["s1"][idx]
    for i in idx:
        c = norm(T["text"][i])
        vote[i] = sum(a == c for a in answers) / max(len(answers), 1)
        ncand[i] = len(idx)
        isfirst[i] = float(T["ci"][i] == 0)
        s1rel[i] = T["s1"][i] - np.nanmax(s1s)
        nans[i] = len(T["text"][i].split())
    v0 = vote[idx[0]]
    for i in idx:
        agree_first[i] = v0
s1 = E.E19.impute(T["s1"], T["s1"])


def stack(cols):
    X = np.column_stack(cols)
    oof = np.zeros(n)
    for a, b in folds:
        oof[b] = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(X[a], W[a]).predict_proba(X[b])[:, 1]
    return oof


first = T["ci"] == 0
variants = {
    "S2 (K21: 3 layers + s1)": [oof_l, s1],
    "+ vote share": [oof_l, s1, vote],
    "+ vote, n distinct": [oof_l, s1, vote, ncand],
    "+ vote, n distinct, is-first, s1 gap, length": [oof_l, s1, vote, ncand, isfirst, s1rel, nans],
    "+ all above + first answer's vote": [oof_l, s1, vote, ncand, isfirst, s1rel, nans, agree_first],
    "consistency only (vote, n distinct, s1)": [s1, vote, ncand],
}
res = {"auroc": {}}
S_by = {}
for name, cols in variants.items():
    o = stack(cols)
    S_by[name] = o
    res["auroc"][name] = {"all": E.E19.auc(o, W.astype(bool)), "first": E.E19.auc(o[first], W[first].astype(bool))}
    print(f"{name:48s} AUROC all {res['auroc'][name]['all']:.4f} first {res['auroc'][name]['first']:.4f}", flush=True)

# policies, certified on half of TRAIN questions, read on the other half
pc = E.fit_pc(J)
flag = E.flags_for(pc, J, list(J["jobs"]), use_oof=True)


def units_for(S):
    return E.units(T, J, S, T["wrong"], flag, E.TRAIN_SPLITS)


def best_policy(U, t):
    """Always the lowest-S2 candidate (new photo if flagged); answer if its S2 <= t."""
    s = np.where(U["flag"], np.minimum(U["snm"], np.inf), U["sfm"])
    w = np.where(U["flag"], U["wnm"], U["wfm"])
    ans = s <= t
    path = np.where(ans, "first", "none").astype(object)
    return path, w & ans, U["flag"].copy()


def certify_generic(pol, U, grid, alpha=E.ALPHA, delta=E.DELTA):
    chosen = -np.inf
    for lam in np.sort(grid):
        p, w, _ = pol(U, lam); a = p != "none"; nn, kk = int(a.sum()), int((w & a).sum())
        if nn and binom.cdf(kk, nn, alpha) > delta:
            break
        chosen = lam
    return chosen


def sub(U, m):
    return {k: (np.asarray(v)[m] if not isinstance(v, list) else [x for x, y in zip(v, m) if y]) for k, v in U.items()}


rng = np.random.default_rng(20261128)
POL = {"v2 (K21)": lambda U, t: E.policy(U, t, True), "best candidate always": best_policy}
res["split"] = {}
for name in ("S2 (K21: 3 layers + s1)", "+ vote, n distinct, is-first, s1 gap, length", "+ all above + first answer's vote"):
    S = np.full(n, np.inf); S[:] = S_by[name]
    U = units_for(S)
    qs = np.array(U["q"]); uq = np.unique(qs)
    grid = np.quantile(S[first], E.GRID_LEVELS)
    for pname, pol in POL.items():
        acc = []
        for rep in range(20):
            half = set(rng.choice(uq, len(uq) // 2, replace=False))
            m = np.array([q in half for q in qs])
            t = certify_generic(pol, sub(U, m), grid)
            p, w, rq = pol(sub(U, ~m), t)
            d = E.per100(p, w, rq)
            acc.append((d["right"], d["wrong"], d["answered"], d["error_rate"] or 0))
        a = np.array(acc).mean(0)
        res["split"][f"{name} | {pname}"] = {"right": a[0], "wrong": a[1], "answered": a[2], "error_rate": a[3]}
        print(f"{name[:30]:30s} | {pname:22s} held-out half: right {a[0]:.1f} wrong {a[1]:.1f} answered {a[2]:.1f} error {a[3]:.1f}%", flush=True)
    # plain and answer-all, same held-out sense (no cutoff)
    p, w, rq = best_policy(U, np.inf)
    res["split"][f"{name} | answer all (best candidate)"] = E.per100(p, w, rq)
    print(f"{name[:30]:30s} | answer all: right {100 * (~w).mean():.1f}; plain right {100 * (~U['wf0']).mean():.1f}", flush=True)
json.dump(res, open(OUT / "v3_explore.json", "w"), indent=1, default=float)
print("done", f"{time.time() - t0:.0f}s")
