"""DAU-VLM v2 exploration on TRAIN only (fresh 545 x 7 versions + Part A 272 clear). Part B (TEST) is never loaded.

Exploratory, not a test: every number here is out-of-fold on TRAIN, folds grouped by question (all versions of a
question in one fold). Purpose: find which changes could raise coverage and right answers before any new run is
pre-declared. Writes results/innovation/V2_explore/v2_explore.json and prints a summary.
Run: python code/v2_explore.py results/innovation/K20_outputs results/innovation/V2_explore
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binom
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k20_eval as E  # noqa: E402

SEED, ALPHA, DELTA = 20261127, 0.20, 0.10
NEWV = {"blur": "blur05", "occlude": "occ025", "lowlight": "dark060"}


def load_train(k20_dir):
    k20_dir = Path(k20_dir)
    meta = [json.loads(l) for l in open(k20_dir / "meta.jsonl")]
    keep = {m["key"]: m for m in meta if m["split"] in ("fresh", "partA")}       # TEST (partB) never kept
    hid, img = {}, {}
    for s in sorted(k20_dir.glob("hid_*.npz")):
        z = np.load(s); keys = z["keys"].tolist(); idx = [k for k, key in enumerate(keys) if key in keep]
        if idx:
            zh, zi = z["hid"][idx], z["img"][idx]
            for j, k in enumerate(idx):
                hid[keys[k]], img[keys[k]] = zh[j, 0].astype(np.float32), zi[j].astype(np.float32)   # (3,H) each
    st = E.stored_labels()
    rows = []
    for key, m in keep.items():
        sp = "fresh" if m["split"] == "fresh" else "val"
        lab = st.get((sp, m["item"], m["version"]))
        if lab is None or not m.get("finite") or key not in hid:
            continue
        rows.append({**m, "wrong": int(lab["error"]) == 1, "wrong_vqa": int(lab["error_vqa"]) == 1})
    d = {"key": [r["key"] for r in rows], "item": np.array([r["item"] for r in rows]),
         "split": [r["split"] for r in rows], "version": [r["version"] for r in rows],
         "a0": [r.get("a0") or "" for r in rows],
         "H": np.stack([hid[r["key"]] for r in rows]), "I": np.stack([img[r["key"]] for r in rows]),
         "s1_tf": E.E19._num([r.get("s1_tf") for r in rows]), "ve": E.E19._num([r.get("ve") for r in rows]),
         "q": E.E19._num([r.get("q") for r in rows]),
         "y": np.array([r["wrong"] for r in rows]).astype(int), "y_vqa": np.array([r["wrong_vqa"] for r in rows]).astype(int)}
    d["g"] = np.array([f"{s}|{i}" for s, i in zip(d["split"], d["item"])])
    return d


def folds(y, g, seed=SEED):
    return list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, g))


def probe(c=0.01, k=64):
    return make_pipeline(StandardScaler(), PCA(k, random_state=SEED), LogisticRegression(C=c, max_iter=5000))


def oof_logit(X, y, F, make):
    o = np.zeros(len(y))
    for a, b in F:
        m = make().fit(X[a], y[a])
        o[b] = m.decision_function(X[b]) if hasattr(m, "decision_function") else m.predict_proba(X[b])[:, 1]
    return o


def stack_oof(cols, y, F):
    Xs = np.column_stack(cols); o = np.zeros(len(y))
    for a, b in F:
        o[b] = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(Xs[a], y[a]).predict_proba(Xs[b])[:, 1]
    return o


def auc(s, y):
    return float(roc_auc_score(y, s))


def ltt(s, w, levels, alpha=ALPHA, delta=DELTA):
    chosen = -np.inf
    for lam in np.quantile(s, levels):
        sel = s <= lam; n, k = int(sel.sum()), int(w[sel].sum())
        if n and binom.cdf(k, n, alpha) > delta:
            break
        chosen = float(lam)
    return chosen


def plain(s, w, alpha=ALPHA):
    o = np.argsort(s); cw = np.cumsum(w[o]); n = np.arange(1, len(s) + 1)
    ok = np.where(cw / n <= alpha)[0]
    return float(s[o][ok.max()]) if len(ok) else -np.inf


def crc(s, w, alpha=ALPHA):
    """Expected-risk version: largest cutoff with (k + 1) / (n + 1) <= alpha on the calibration half."""
    o = np.argsort(s); cw = np.cumsum(w[o]); n = np.arange(1, len(s) + 1)
    ok = np.where((cw + 1) / (n + 1) <= alpha)[0]
    return float(s[o][ok.max()]) if len(ok) else -np.inf


def split_eval(S, w, g, rule, reps=200, seed=SEED):
    """Random half/half splits by question: cutoff on one half, coverage/risk on the other."""
    rng = np.random.default_rng(seed); ug = np.unique(g); cov, risk, over = [], [], 0
    for _ in range(reps):
        cal = set(rng.choice(ug, len(ug) // 2, replace=False)); m = np.array([x in cal for x in g])
        t = rule(S[m], w[m]); ans = S[~m] <= t
        cov.append(ans.mean()); r = w[~m][ans].mean() if ans.any() else 0.0; risk.append(r); over += r > ALPHA
    return {"coverage": float(np.mean(cov)), "risk": float(np.mean(risk)), "share_over_limit": over / reps}


def norm(a):
    a = re.sub(r"[^a-z0-9 ]", " ", a.lower()); a = re.sub(r"\b(a|an|the)\b", " ", a)
    return " ".join(a.split())


def main(k20_dir, out_dir):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    d = load_train(k20_dir); y = d["y"]; F = folds(y, d["g"]); R = {"n": int(len(y)), "questions": int(len(np.unique(d["g"]))),
                                                                     "error": float(y.mean())}
    s1 = E.E19.impute(d["s1_tf"], d["s1_tf"]); ve = E.E19.impute(d["ve"], d["ve"]); q = np.where(np.isfinite(d["q"]), d["q"], 0.5)
    HM, HP, HA = d["H"][:, 2], d["H"][:, 0], d["H"][:, 1]
    # ---- A. ranking
    A = {}
    lm = oof_logit(HM, y, F, lambda: probe()); A["probe_M"] = auc(lm, y)
    S0 = stack_oof([lm, s1, ve, q], y, F); A["K20_recipe"] = auc(S0, y)
    lcat = oof_logit(d["H"].reshape(len(y), -1), y, F, lambda: probe(0.01, 128)); A["probe_PAM_128"] = auc(lcat, y)
    lp = oof_logit(HP, y, F, lambda: probe()); la = oof_logit(HA, y, F, lambda: probe())
    A["probe_P"], A["probe_A"] = auc(lp, y), auc(la, y)
    li8 = oof_logit(d["I"][:, 1], y, F, lambda: probe()); A["img8_as_error_probe"] = auc(li8, y)
    li16 = oof_logit(d["I"][:, 2], y, F, lambda: probe()); A["img16_as_error_probe"] = auc(li16, y)
    for c in (0.003, 0.03, 0.1):
        A[f"probe_M_C{c}"] = auc(oof_logit(HM, y, F, lambda c=c: probe(c)), y)
    for k in (32, 128, 256):
        A[f"probe_M_PCA{k}"] = auc(oof_logit(HM, y, F, lambda k=k: probe(0.01, k)), y)
    S_all = stack_oof([lm, lp, la, li8, li16, s1, ve, q], y, F); A["stack_all_positions_and_image"] = auc(S_all, y)
    S_cat = stack_oof([lcat, li8, li16, s1, ve, q], y, F); A["stack_PAMcat_image"] = auc(S_cat, y)
    hgb = lambda: make_pipeline(StandardScaler(), PCA(64, random_state=SEED), HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=SEED))  # noqa: E731
    A["hgb_on_M_PCA64"] = auc(oof_logit(HM, y, F, hgb), y)
    R["A_ranking_auroc"] = A
    # ---- C. learning curve (probe_M + stack), more training questions -> better?
    C = {}
    rng = np.random.default_rng(SEED)
    for frac in (0.25, 0.5, 0.75, 1.0):
        vals = []
        for rep in range(3):
            o = np.full(len(y), np.nan)
            for a, b in F:
                ga = np.unique(d["g"][a]); keepg = set(rng.choice(ga, max(10, int(frac * len(ga))), replace=False)) if frac < 1 else set(ga)
                aa = np.array([i for i in a if d["g"][i] in keepg])
                pm = probe().fit(HM[aa], y[aa]); la_ = pm.decision_function(HM[aa]) ; lb = pm.decision_function(HM[b])
                st = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(np.column_stack([la_, s1[aa], ve[aa], q[aa]]), y[aa])
                o[b] = st.predict_proba(np.column_stack([lb, s1[b], ve[b], q[b]]))[:, 1]
            vals.append(auc(o, y))
            if frac == 1.0:
                break
        C[str(frac)] = {"auroc": float(np.mean(vals)), "train_questions_per_fold": int(frac * 0.8 * R["questions"])}
    R["C_learning_curve"] = C
    # ---- B. cutoff rules on the K20-recipe scores (and on the best stack)
    w = y.astype(bool); B = {}
    fine = np.round(np.arange(0.01, 1.0001, 0.01), 2)
    for name, S in (("K20_recipe", S0), ("stack_all", S_all)):
        B[name] = {"LTT_5pct_grid (K20)": split_eval(S, w, d["g"], lambda s, ww: ltt(s, ww, E.IE.LTT_LEVELS)),
                   "LTT_1pct_grid": split_eval(S, w, d["g"], lambda s, ww: ltt(s, ww, fine)),
                   "expected_risk (CRC-style)": split_eval(S, w, d["g"], crc),
                   "plain (no guarantee)": split_eval(S, w, d["g"], plain)}
    R["B_cutoff_rules"] = B
    # ---- D. after a new photo: does agreement between the two answers help?
    t20 = ltt(S0, w, E.IE.LTT_LEVELS)
    idx = {(i, v): k for k, (i, v, s) in enumerate(zip(d["item"].tolist(), d["version"], d["split"])) if s == "fresh"}
    pairs = [(idx[(i, c)], idx[(i, n)]) for (i, c) in list(idx) for cc, n in NEWV.items() if c == cc and (i, n) in idx]
    pf = np.array([p[0] for p in pairs]); pn = np.array([p[1] for p in pairs])
    asked = S0[pf] > t20
    agree = np.array([norm(d["a0"][a]) == norm(d["a0"][b]) and norm(d["a0"][a]) != "" for a, b in pairs])
    Dd = {"pairs": int(len(pairs)), "asked": int(asked.sum()), "new_photo_error_among_asked": float(y[pn][asked].mean()),
          "agree_share_among_asked": float(agree[asked].mean()),
          "new_photo_error_if_agree": float(y[pn][asked & agree].mean()) if (asked & agree).any() else None,
          "new_photo_error_if_disagree": float(y[pn][asked & ~agree].mean()) if (asked & ~agree).any() else None}
    ya = y[pn][asked]; ga = d["g"][pn][asked]; Fa = folds(ya, ga)
    s_new = S0[pn][asked]; s_first = S0[pf][asked]
    S2 = stack_oof([s_new, s_first, agree[asked].astype(float)], ya, Fa)
    Dd["auroc_new_S_only"] = auc(s_new, ya); Dd["auroc_two_photo_stack"] = auc(S2, ya)
    Dd["answered_after_new_photo_K20_rule"] = split_eval(s_new, ya.astype(bool), ga, lambda s, ww: t20)
    Dd["answered_after_new_photo_two_photo_LTT"] = split_eval(S2, ya.astype(bool), ga, lambda s, ww: ltt(s, ww, fine))
    Dd["answered_after_new_photo_newS_LTT"] = split_eval(s_new, ya.astype(bool), ga, lambda s, ww: ltt(s, ww, fine))
    R["D_two_photo"] = Dd
    # ---- E. VQA-accuracy label: same ranking?
    R["E_vqa_label_auroc_K20_recipe"] = auc(stack_oof([oof_logit(HM, d["y_vqa"], folds(d["y_vqa"], d["g"]), lambda: probe()), s1, ve, q],
                                                      d["y_vqa"], folds(d["y_vqa"], d["g"])), d["y_vqa"])
    json.dump(R, open(out_dir / "v2_explore.json", "w"), indent=1)
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
