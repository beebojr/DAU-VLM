"""V3 exploration, round 2, TRAIN only (uses the cached out-of-fold layer logits from v3_explore.py).
Adds cross-photo agreement features and policy variants; reports held-out-half results with new-photo requests and a
per-condition breakdown. No TEST file is read.  python code/v3_explore2.py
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
t0 = time.time()
R = E.INNOV / "K21_outputs"
parts = {p: E.load_part(R / p) for p in ("train_k20set", "train_new")}
rows = E.K20E.load(E.INNOV / "K20_outputs")[0]
stored = {r["key"]: r["lab"] for r in rows if r["lab"] is not None}
T, J = E.build(parts, stored)
for p in parts.values():
    p["hid"].clear()
W = T["wrong"].astype(int); n = len(W); groups = np.array(T["group"])
oof_l = np.load(OUT / "oof_layers.npz")["oof_l"]
folds = E._folds(W, groups)
first = T["ci"] == 0


def norm(a):
    a = re.sub(r"[^a-z0-9 ]", " ", (a or "").lower()); a = re.sub(r"\b(a|an|the)\b", " ", a)
    return " ".join(a.split())


def answers_of(key):
    j = J["jobs"].get(key)
    if j is None:
        return []
    return [a for a in [norm(j.get("a0"))] + [norm(s) for s in j.get("samples", [])] if a]


PAIR = {}
for k, j in J["jobs"].items():
    sp, it, v = k.split("|")
    if v in E.NEW and E.NEW[v] != v:
        PAIR[k] = f"{sp}|{it}|{E.NEW[v]}"; PAIR[f"{sp}|{it}|{E.NEW[v]}"] = k
vote, ncand, isfirst, s1rel, nans, xvote, haspair = (np.zeros(n) for _ in range(7))
for k, idx in J["cands"].items():
    own = answers_of(k)
    other = answers_of(PAIR[k]) if k in PAIR else []
    s1s = T["s1"][idx]
    for i in idx:
        c = norm(T["text"][i])
        vote[i] = sum(a == c for a in own) / max(len(own), 1)
        ncand[i] = len(idx); isfirst[i] = float(T["ci"][i] == 0)
        s1rel[i] = T["s1"][i] - np.nanmax(s1s); nans[i] = len(T["text"][i].split())
        if other:
            haspair[i] = 1.0; xvote[i] = sum(a == c for a in other) / len(other)
s1 = E.E19.impute(T["s1"], T["s1"])


def stack(cols):
    X = np.column_stack(cols); oof = np.zeros(n)
    for a, b in folds:
        oof[b] = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(X[a], W[a]).predict_proba(X[b])[:, 1]
    return oof


base = [oof_l, s1]
feat = base + [vote, ncand, isfirst, s1rel, nans]
S_k21 = stack(base)
S_f = stack(feat)
S_fx = stack(feat + [xvote, haspair])                 # cross-photo: only usable for a photo whose pair was taken
res = {"auroc": {n_: {"all": E.E19.auc(s, W.astype(bool)), "first": E.E19.auc(s[first], W[first].astype(bool))}
                 for n_, s in (("K21 S2", S_k21), ("+ agreement", S_f), ("+ agreement + cross-photo", S_fx))}}
print(json.dumps(res["auroc"], indent=0), flush=True)

pc = E.fit_pc(J)
flag = E.flags_for(pc, J, list(J["jobs"]), use_oof=True)


def U_for(S_first_photo, S_new_photo):
    """Units where first-photo candidates are scored with S_first_photo and new-photo candidates with S_new_photo."""
    U = E.units(T, J, S_first_photo, T["wrong"], flag, E.TRAIN_SPLITS)
    Un = E.units(T, J, S_new_photo, T["wrong"], flag, E.TRAIN_SPLITS)
    for k in ("sn0", "wn0", "snm", "wnm"):
        U[k] = Un[k]
    return U


def pol_best(U, t):                 # flagged: new photo's best; else first photo's best
    s = np.where(U["flag"], U["snm"], U["sfm"]); w = np.where(U["flag"], U["wnm"], U["wfm"])
    a = s <= t
    return np.where(a, "first", "none").astype(object), w & a, U["flag"].copy()


def pol_union(U, t):                # flagged: best of both photos' candidates
    useN = U["snm"] <= U["sfm"]
    s = np.where(U["flag"], np.minimum(U["snm"], U["sfm"]), U["sfm"])
    w = np.where(U["flag"], np.where(useN, U["wnm"], U["wfm"]), U["wfm"])
    a = s <= t
    return np.where(a, "first", "none").astype(object), w & a, U["flag"].copy()


def pol_lazy(U, t):                 # ask for a new photo only if the first photo's best is not safe
    a1 = U["sfm"] <= t
    a2 = ~a1 & U["flag"] & (U["snm"] <= t)
    path = np.full(len(a1), "none", dtype=object); path[a1] = "first"; path[a2] = "new"
    w = np.where(a1, U["wfm"], np.where(a2, U["wnm"], False))
    return path, w, ~a1 & U["flag"]


def certify(pol, U, grid):
    chosen = -np.inf
    for lam in np.sort(grid):
        p, w, _ = pol(U, lam); a = p != "none"; nn, kk = int(a.sum()), int((w & a).sum())
        if nn and binom.cdf(kk, nn, E.ALPHA) > E.DELTA:
            break
        chosen = lam
    return chosen


def sub(U, m):
    return {k: (np.asarray(v)[m] if not isinstance(v, list) else [x for x, y in zip(v, m) if y]) for k, v in U.items()}


rng = np.random.default_rng(20261128)
configs = {
    "v2 policy, K21 S2": (lambda U, t: E.policy(U, t, True), S_k21, S_k21),
    "best, K21 S2": (pol_best, S_k21, S_k21),
    "best, +agreement": (pol_best, S_f, S_f),
    "lazy new photo, +agreement": (pol_lazy, S_f, S_f),
    "union, +agreement (+cross-photo on flagged)": (pol_union, S_f, S_fx),
    "best, +agreement (+cross-photo on new photo)": (pol_best, S_f, S_fx),
}
res["split"] = {}
splits = []
U0 = E.units(T, J, S_k21, T["wrong"], flag, E.TRAIN_SPLITS)
qs = np.array(U0["q"]); uq = np.unique(qs)
for rep in range(30):
    half = set(rng.choice(uq, len(uq) // 2, replace=False)); splits.append(np.array([q in half for q in qs]))
for name, (pol, Sf, Sn) in configs.items():
    U = U_for(Sf, Sn)
    grid = np.quantile(Sf[first], E.GRID_LEVELS)
    acc, per = [], {c: [] for c in E.FIRST}
    for m in splits:
        t = certify(pol, sub(U, m), grid)
        Ut = sub(U, ~m); p, w, rq = pol(Ut, t)
        d = E.per100(p, w, rq); acc.append((d["right"], d["wrong"], d["answered"], d["error_rate"] or 0, d["requests"]))
        cond = np.array(Ut["cond"])
        for c in E.FIRST:
            mm = cond == c
            dc = E.per100(p[mm], w[mm], rq[mm]); per[c].append((dc["right"], dc["error_rate"] or 0))
    a = np.array(acc); hi = np.mean(a[:, 3] > 20)
    res["split"][name] = {"right": a[:, 0].mean(), "wrong": a[:, 1].mean(), "answered": a[:, 2].mean(), "error_rate": a[:, 3].mean(),
                          "requests": a[:, 4].mean(), "share_halves_over_20": hi,
                          "per_condition": {c: {"right": np.mean([x[0] for x in v]), "error_rate": np.mean([x[1] for x in v])} for c, v in per.items()}}
    pcs = " ".join(f"{c[:5]} {res['split'][name]['per_condition'][c]['right']:.1f}/{res['split'][name]['per_condition'][c]['error_rate']:.0f}%" for c in E.FIRST)
    print(f"{name:46s} right {a[:,0].mean():5.1f} wrong {a[:,1].mean():5.1f} ans {a[:,2].mean():5.1f} err {a[:,3].mean():4.1f}% (halves>20%: {hi:.0%}) asks {a[:,4].mean():5.1f} | {pcs}", flush=True)
# answer everything
for name, (pol, Sf, Sn) in (("answer all, best, +agreement", (pol_best, S_f, S_f)), ("answer all, union, +agreement+cross", (pol_union, S_f, S_fx))):
    U = U_for(Sf, Sn); p, w, rq = pol(U, np.inf); d = E.per100(p, w, rq)
    res["split"][name] = d
    cond = np.array(U["cond"])
    pcs = " ".join(f"{c[:5]} {100 * (~w[cond == c]).mean():.1f} (plain {100 * (~U['wf0'][cond == c]).mean():.1f})" for c in E.FIRST)
    print(f"{name:46s} right {d['right']:5.1f} wrong {d['wrong']:5.1f} asks {d['requests']:5.1f} | plain right {100 * (~U['wf0']).mean():.1f} | {pcs}", flush=True)
json.dump(res, open(OUT / "v3_explore2.json", "w"), indent=1, default=float)
print("done", f"{time.time() - t0:.0f}s")
