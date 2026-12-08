"""Pilot A (offline, TRAIN only), read by docs/research_gap/PILOT_A_PLAN.md (sha c4d13d6279fb9e27).

  python code/pilot_a.py <out_dir>

Exploratory: fresh 545 K12 questions x 7 versions, K20 saved features, stored LAVE labels. No test set is used.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k19_eval as E19  # noqa: E402
import k20_eval as K20  # noqa: E402

ROOT = HERE.parent
K20_OUT = ROOT / "results" / "innovation" / "K20_outputs"
SEED = 20261201
C = 0.01
DAM = ["blur", "occlude", "lowlight"]
NEWV = {"blur": "blur05", "occlude": "occ025", "lowlight": "dark060"}
B = 2000


def load():
    meta = {json.loads(l)["key"]: json.loads(l) for l in open(K20_OUT / "meta.jsonl")}
    P, M, IMG = {}, {}, {}
    for s in sorted(K20_OUT.glob("hid_*.npz")):
        z = np.load(s)
        for k, key in enumerate(z["keys"].tolist()):
            if not key.startswith("fresh|"):
                continue
            P[key] = z["hid"][k, 0, 0].astype(np.float32)
            M[key] = z["hid"][k, 0, 2].astype(np.float32)
            IMG[key] = z["img"][k, 1].astype(np.float32)
    st = K20.stored_labels()
    rows = {}
    for key, m in meta.items():
        if m["split"] != "fresh" or key not in P:
            continue
        lab = st.get(("fresh", m["item"], m["version"]))
        if lab is None or not m.get("finite"):
            continue
        rows[(m["item"], m["version"])] = {**m, "wrong": int(lab["error"]) == 1}
    return rows, P, M, IMG


def oof(X, y, groups, folds, c=C):
    out = np.zeros(len(y))
    for a, b in folds:
        if len(set(y[a])) < 2:
            out[b] = 0.0; continue
        out[b] = E19.pipe(c, X.shape[1], len(a)).fit(X[a], y[a]).decision_function(X[b])
    return out


def oof_stack(Z, y, folds):
    out = np.zeros(len(y))
    for a, b in folds:
        out[b] = LogisticRegression(C=1.0, max_iter=5000).fit(Z[a], y[a]).decision_function(Z[b])
    return out


def gfolds(groups, n=5):
    # GroupKFold with a seeded shuffle of group ids (keeps all versions of a question together)
    rng = np.random.default_rng(SEED)
    ug = np.array(sorted(set(groups))); perm = rng.permutation(len(ug))
    gid = {g: int(np.where(perm == i)[0][0]) % n for i, g in enumerate(ug)}
    f = np.array([gid[g] for g in groups])
    return [(np.where(f != k)[0], np.where(f == k)[0]) for k in range(n)]


def boot_delta(y, s1, s2, groups, b=B):
    rng = np.random.default_rng(SEED)
    ug = np.array(sorted(set(groups))); idx = {g: np.where(np.array(groups) == g)[0] for g in ug}
    d = []
    for _ in range(b):
        ii = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        if len(set(y[ii])) < 2:
            continue
        d.append(roc_auc_score(y[ii], s2[ii]) - roc_auc_score(y[ii], s1[ii]))
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main(out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    rows, P, M, IMG = load()
    items = sorted({i for i, _ in rows})
    full = [i for i in items if all((i, v) in rows for v in ["clean"] + DAM + list(NEWV.values()))]
    rep = {"plan_sha": "c4d13d6279fb9e27", "n_items": len(full)}

    # ---- S: v1 stack fitted OOF on all 7 versions of the full items
    keys = [(i, v) for i in full for v in ["clean"] + DAM + list(NEWV.values())]
    g_all = [i for i, _ in keys]
    f_all = gfolds(g_all)
    y_all = np.array([rows[k]["wrong"] for k in keys], int)
    XM = np.stack([M[rows[k]["key"]] for k in keys])
    s1 = E19._num([rows[k]["s1_tf"] for k in keys]); ve = E19._num([rows[k]["ve"] for k in keys])
    q = E19._num([rows[k]["q"] for k in keys])
    pl = oof(XM, y_all, g_all, f_all)
    Z = np.column_stack([pl, E19.impute(s1, s1), E19.impute(ve, ve), np.where(np.isfinite(q), q, 0.5)])
    S_all = oof_stack(Z, y_all, f_all)
    S = {k: S_all[n] for n, k in enumerate(keys)}
    rep["S_auroc_all"] = float(roc_auc_score(y_all, S_all))

    # ---- Q1 survival
    q1 = {}
    for c in DAM:
        cr = [i for i in full if not rows[(i, "clean")]["wrong"]]
        q1[c] = 100 * np.mean([not rows[(i, c)]["wrong"] for i in cr])
    rep["Q1_survival_pct"] = q1

    # ---- damaged rows
    dk = [(i, c) for i in full for c in DAM]
    g_d = [i for i, _ in dk]; f_d = gfolds(g_d)
    XP = np.stack([P[rows[k]["key"]] for k in dk]); XI = np.stack([IMG[rows[k]["key"]] for k in dk])
    feats = {"a_img": XI, "b_P": XP, "c_P+img": np.hstack([XP, XI])}

    # Q2: first damaged photo suffices (right)
    y2 = np.array([not rows[k]["wrong"] for k in dk], int)
    sc2 = {n: oof(X, y2, g_d, f_d) for n, X in feats.items()}
    sc2["d_selfcheck"] = -np.array([S[k] for k in dk])
    rep["Q2_auroc"] = {n: float(roc_auc_score(y2, s)) for n, s in sc2.items()}
    rep["Q2_auroc_by_type"] = {n: {c: float(roc_auc_score(y2[[k[1] == c for k in dk]], s[[k[1] == c for k in dk]]))
                                   for c in DAM} for n, s in sc2.items()}
    rep["Q2_delta_c_minus_a"] = {"point": rep["Q2_auroc"]["c_P+img"] - rep["Q2_auroc"]["a_img"],
                                 "ci95": boot_delta(y2, sc2["a_img"], sc2["c_P+img"], g_d)}
    rep["C1"] = bool(rep["Q2_delta_c_minus_a"]["point"] >= 0.03 and rep["Q2_delta_c_minus_a"]["ci95"][0] > 0)

    # Q3: among first-wrong damaged rows, is the new photo's first answer right?
    sub = np.array([rows[k]["wrong"] for k in dk])
    y3_full = np.array([not rows[(k[0], NEWV[k[1]])]["wrong"] for k in dk], int)
    sc3_full = {}
    for n, X in feats.items():
        o = np.zeros(len(dk))
        for a, b in f_d:
            aa = a[sub[a]]
            o[b] = E19.pipe(C, X.shape[1], len(aa)).fit(X[aa], y3_full[aa]).decision_function(X[b])
        sc3_full[n] = o
    # self-check on the first answer as a recoverability score (lower risk -> more recoverable? use -S)
    sc3_full["d_selfcheck"] = -np.array([S[k] for k in dk])
    rep["Q3_n"] = int(sub.sum()); rep["Q3_recoverable_rate"] = float(y3_full[sub].mean())
    rep["Q3_auroc"] = {n: float(roc_auc_score(y3_full[sub], s[sub])) for n, s in sc3_full.items()}
    rep["C2"] = bool(max(rep["Q3_auroc"][n] for n in ("b_P", "c_P+img", "d_selfcheck")) >= 0.65)

    # ---- Q4 policy simulation (per 100 first photos over clear + 3 damaged)
    best3 = max(("b_P", "c_P+img", "a_img"), key=lambda n: rep["Q3_auroc"][n])
    R = {k: sc3_full[best3][n] for n, k in enumerate(dk)}
    rep["Q4_recov_score"] = best3

    def run(policy, t, r=None):
        right = wrong = req = 0
        for i in full:
            k = (i, "clean")
            if S[k] <= t:
                right += not rows[k]["wrong"]; wrong += rows[k]["wrong"]
            for c in DAM:
                k = (i, c); kn = (i, NEWV[c])
                if policy != "always" and S[k] <= t:
                    right += not rows[k]["wrong"]; wrong += rows[k]["wrong"]; continue
                ask = policy in ("always", "v1") or (policy == "evidence" and R[k] >= r)
                if ask:
                    req += 1
                    if S[kn] <= t:
                        right += not rows[kn]["wrong"]; wrong += rows[kn]["wrong"]
        n = 4 * len(full)
        return {"t": float(t), "r": r, "right": 100 * right / n, "wrong": 100 * wrong / n, "requests": 100 * req / n,
                "wrong_among": 100 * wrong / max(right + wrong, 1)}

    grid = np.quantile(S_all, np.linspace(0.01, 1.0, 100))

    def best(policy, r=None):
        ok = [run(policy, t, r) for t in grid]
        ok = [o for o in ok if o["wrong_among"] <= 17.0]
        return max(ok, key=lambda o: o["right"]) if ok else None

    q4 = {"always": best("always"), "v1": best("v1")}
    rq = np.quantile(list(R.values()), [0.0, 0.25, 0.5, 0.75])
    q4["evidence"] = [best("evidence", float(r)) for r in rq]
    rep["Q4"] = q4
    base = q4["always"]
    rep["C3"] = bool(any(e and (base["requests"] - e["requests"] >= 20) and (base["right"] - e["right"] <= 1)
                         for e in q4["evidence"]))
    json.dump(rep, open(out / "pilot_a.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
