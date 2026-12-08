"""Post-hoc, descriptive only: the V3 'best candidate + retake damaged photos' policy with K21's S2 (no new features),
cutoff certified on all of TRAIN (out of fold), applied to K21's TEST cases (K21_cases.csv). Not a test; the idea was
seen on TEST, so confirmation needs new questions.  python code/v3_posthoc_test.py
"""
import csv
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import binom

warnings.simplefilter("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import k21_eval as E  # noqa: E402

R = E.INNOV / "K21_outputs"
parts = {p: E.load_part(R / p) for p in ("train_k20set", "train_new")}
rows = E.K20E.load(E.INNOV / "K20_outputs")[0]
stored = {r["key"]: r["lab"] for r in rows if r["lab"] is not None}
T, J = E.build(parts, stored)
for p in parts.values():
    p["hid"].clear()
W = T["wrong"].astype(int)
oof_l = np.load(E.INNOV / "V3_explore" / "oof_layers.npz")["oof_l"]
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
X = np.column_stack([oof_l, E.E19.impute(T["s1"], T["s1"])]); S = np.zeros(len(W))
for a, b in E._folds(W, T["group"]):
    S[b] = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(X[a], W[a]).predict_proba(X[b])[:, 1]
pc = E.fit_pc(J); flag = E.flags_for(pc, J, list(J["jobs"]), use_oof=True)
U = E.units(T, J, S, T["wrong"], flag, E.TRAIN_SPLITS)
grid = np.quantile(S[T["ci"] == 0], E.GRID_LEVELS)
s_tr = np.where(U["flag"], U["snm"], U["sfm"]); w_tr = np.where(U["flag"], U["wnm"], U["wfm"])
t = -np.inf
for lam in np.sort(grid):
    a = s_tr <= lam; nn, kk = int(a.sum()), int((w_tr & a).sum())
    if nn and binom.cdf(kk, nn, E.ALPHA) > E.DELTA:
        break
    t = float(lam)
out = {"t": t}
print("certified t on TRAIN", round(t, 4))
with open(E.INNOV / "K21_report" / "K21_cases.csv", newline="") as fh:
    C = list(csv.DictReader(fh))
for S_ in ("TEST-B", "TEST-fresh"):
    Rr = [r for r in C if r["set"] == S_]
    fl = np.array([r["flag"] == "1" for r in Rr]); g = lambda k: np.array([float(r[k]) for r in Rr])  # noqa: E731
    s = np.where(fl, g("S2_best_new"), g("S2_best_first")); w = np.where(fl, g("wrong_best_new") == 1, g("wrong_best_first") == 1)
    ans = s <= t; cond = np.array([r["condition"] for r in Rr])
    v2r = np.array([r["v2_path"] != "none" and r["v2_wrong"] == "0" for r in Rr]); v2a = np.array([r["v2_path"] != "none" for r in Rr])
    pl = g("wrong_first") == 0
    d = {"right": 100 * (ans & ~w).mean(), "wrong": 100 * (ans & w).mean(), "answered": 100 * ans.mean(),
         "error_rate": 100 * (ans & w).sum() / max(ans.sum(), 1), "requests": 100 * fl.mean(),
         "v2_right": 100 * v2r.mean(), "v2_answered": 100 * v2a.mean(), "plain_right": 100 * pl.mean(),
         "answer_all_right": 100 * (~w).mean(), "answer_all_wrong": 100 * w.mean(), "per_condition": {}}
    for c in E.FIRST:
        m = cond == c
        d["per_condition"][c] = {"safe_right": 100 * (ans & ~w)[m].mean(), "safe_error": 100 * (ans & w)[m].sum() / max(ans[m].sum(), 1),
                                 "v2_right": 100 * v2r[m].mean(), "plain_right": 100 * pl[m].mean(), "all_right": 100 * (~w[m]).mean()}
    out[S_] = d
    print(S_, {k: round(v, 1) for k, v in d.items() if not isinstance(v, dict)})
    for c, v in d["per_condition"].items():
        print("   ", c, {k: round(x, 1) for k, x in v.items()})
json.dump(out, open(E.INNOV / "V3_explore" / "v3_posthoc_test.json", "w"), indent=1, default=float)
