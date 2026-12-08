"""K21: DAU-VLM v2 (re-answer when the photo is fine), read by docs/K21_DAUVLM_V2_PREDECLARATION.md.

  python code/k21_eval.py <out_dir> <K21_outputs_root> [--k20 results/innovation/K20_outputs] [--b 10000]

<K21_outputs_root> holds the three notebook outputs as sub-folders train_k20set/, train_new/, test/ (each with
jobs.jsonl, cands.jsonl, judge.jsonl, items_refs.json, feat_*.npz, k21_meta.json).

TRAIN = TRAIN-K20 (K20's 4,087 question-versions) + TRAIN-new (545 x 7); TEST-B = Part B 273 x 7; TEST-fresh = 545 x 7
new questions. Nothing is fitted on TEST. K20's DAU-VLM is the frozen comparison: on TEST-B its decisions from
results/innovation/K20_FALLBACK/report/K20_cases.csv, on TEST-fresh its own fit (k20_eval, unchanged) applied to K21's
first-answer features.

Interpretation fixed here (the pre-declaration says "the 0.10, 0.11, ..., 1.00 quantiles of the out-of-fold S2 of TRAIN
first answers"): the quantiles are taken over the first answers of every TRAIN question-version (all 7 versions).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binom
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import decision_policy as D  # noqa: E402
import innov_eval as IE  # noqa: E402
import k14_eval as K  # noqa: E402
import k19_eval as E19  # noqa: E402
import k20_eval as K20E  # noqa: E402
from k06_vse_rep import labels as k06_labels  # noqa: E402

INNOV = ROOT / "results" / "innovation"
FALLBACK = INNOV / "K20_FALLBACK"
SEED = 20261127
C_PROBE = 0.01
LAYERS = [12, 16, 20]
L20 = 2                                   # index of layer 20 in LAYERS (K20's self-check layer)
FIRST, NEW = K20E.FIRST, K20E.NEW
ALPHA, DELTA = IE.ALPHA, IE.DELTA
GRID_LEVELS = np.round(np.arange(0.10, 1.0001, 0.01), 2)
MIN_TRAIN = 7000
COLLAPSE = 0.20
STOP_GAIN = 1.0
PC_MIN_AUROC = 0.70                       # K20's rule for using the photo check
PARTS = ("train_k20set", "train_new", "test")
TRAIN_SPLITS, TESTB, TESTF = ("fresh", "partA", "new"), "partB", "fresh2"
PATHS = ("first", "new", "new_re", "re")


# ----------------------------------------------------------------------------- loading
def _jsonl(path):
    with open(path) as fh:
        return [json.loads(l) for l in fh if l.strip()]


def _json(path):
    with open(path) as fh:
        return json.load(fh)


def load_part(d):
    """One notebook output folder -> jobs {key: rec}, cands [rec], hid {ckey: (3, H) fp16}, img {key: (H,) fp16},
    judge {ckey: rec}, refs {"split|item": [str]}, meta."""
    d = Path(d)
    jobs = {r["key"]: r for r in _jsonl(d / "jobs.jsonl")}
    cands = _jsonl(d / "cands.jsonl")
    judge = {r["ckey"]: r for r in _jsonl(d / "judge.jsonl")} if (d / "judge.jsonl").exists() else {}
    hid, img = {}, {}
    for s in sorted(d.glob("feat_*.npz")):
        with np.load(s) as z:
            zh, zi, zc, zj = z["hid"], z["img"], z["ckeys"].tolist(), z["jkeys"].tolist()
        for k, ck in enumerate(zc):
            hid[ck] = zh[k]
        for k, jk in enumerate(zj):
            img[jk] = zi[k]
    ir = _json(d / "items_refs.json")
    meta = _json(d / "k21_meta.json") if (d / "k21_meta.json").exists() else {}
    return {"jobs": jobs, "cands": cands, "hid": hid, "img": img, "judge": judge, "refs": ir["refs"], "draw": ir.get("draw"),
            "meta": meta}


def build(parts, stored):
    """parts: {name: load_part(...)}; stored: {job key: {"error", "error_vqa"}} for first answers given to the notebooks.
    Returns the candidate table T and the job table J."""
    jobs, img, refs = {}, {}, {}
    rows, H = [], []
    for name, p in parts.items():
        jobs.update(p["jobs"]); img.update(p["img"]); refs.update(p["refs"])
        for c in p["cands"]:
            j = p["jobs"].get(c["key"])
            if j is None:
                continue
            if c["is_first"] and j.get("a0_given"):
                lab = stored.get(c["key"])
            else:
                jr = p["judge"].get(c["ckey"])
                rf = p["refs"].get(c["key"].rsplit("|", 1)[0])
                lab = k06_labels(c["text"], rf, jr["score"]) if (jr is not None and rf) else None
            h = p["hid"].get(c["ckey"])
            rows.append({"ckey": c["ckey"], "key": c["key"], "ci": int(c["ci"]), "text": c["text"], "s1": c.get("s1_tf"),
                         "has_h": h is not None, "finite": bool(c.get("finite")), "lab": lab, "part": name})
            H.append(h if h is not None else np.zeros_like(next(iter(p["hid"].values()))))
    T = {"ckey": [r["ckey"] for r in rows], "key": [r["key"] for r in rows], "ci": np.array([r["ci"] for r in rows]),
         "text": [r["text"] for r in rows], "s1": E19._num([r["s1"] for r in rows]),
         "has_h": np.array([r["has_h"] for r in rows], bool), "finite": np.array([r["finite"] for r in rows], bool),
         "labeled": np.array([r["lab"] is not None for r in rows]),
         "wrong": np.array([bool(r["lab"]["error"]) if r["lab"] is not None else True for r in rows]),
         "wrong_vqa": np.array([bool(r["lab"]["error_vqa"]) if r["lab"] is not None else True for r in rows]),
         "part": [r["part"] for r in rows], "H": np.stack(H) if H else np.zeros((0, len(LAYERS), 1), np.float16)}
    T["ok"] = T["has_h"] & T["finite"]
    T["split"] = [k.split("|")[0] for k in T["key"]]
    T["group"] = ["|".join(k.split("|")[:2]) for k in T["key"]]
    by_job = {}
    for i, k in enumerate(T["key"]):
        by_job.setdefault(k, []).append(i)
    J = {"jobs": jobs, "img": img, "refs": refs, "cands": by_job}
    return T, J


# ----------------------------------------------------------------------------- S2: three layer probes + stacker
def _folds(y, groups, seed=SEED):
    return list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups))


def _dec(model, X, chunk=4096):
    return np.concatenate([model.decision_function(X[a:a + chunk].astype(np.float32)) for a in range(0, len(X), chunk)]) if len(X) else np.zeros(0)


def fit_s2(H, s1, y, groups, seed=SEED):
    y = np.asarray(y, int)
    folds = _folds(y, groups, seed)
    oof_l = np.zeros((len(y), H.shape[1]))
    probes = []
    for li in range(H.shape[1]):
        X = H[:, li, :].astype(np.float32)
        for a, b in folds:
            oof_l[b, li] = E19.pipe(C_PROBE, X.shape[1], len(a)).fit(X[a], y[a]).decision_function(X[b])
        probes.append(E19.pipe(C_PROBE, X.shape[1], len(y)).fit(X, y))
        del X
    Xs = np.column_stack([oof_l, E19.impute(s1, s1)])
    oof = np.zeros(len(y))
    for a, b in folds:
        oof[b] = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(Xs[a], y[a]).predict_proba(Xs[b])[:, 1]
    stack = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(Xs, y)
    return {"probes": probes, "stack": stack, "s1_ref": np.asarray(s1, float), "oof": oof, "oof_layers": oof_l,
            "oof_auroc": E19.auc(oof, y.astype(bool)), "oof_auroc_layers": [E19.auc(oof_l[:, i], y.astype(bool)) for i in range(H.shape[1])],
            "n": int(len(y)), "train_error": float(y.mean())}


def score_s2(fit, H, s1):
    L = np.column_stack([_dec(fit["probes"][li], H[:, li, :]) for li in range(H.shape[1])])
    return fit["stack"].predict_proba(np.column_stack([L, E19.impute(s1, fit["s1_ref"])]))[:, 1]


# ----------------------------------------------------------------------------- photo check (as in K20)
def fit_pc(J, splits=("fresh", "new"), seed=SEED):
    keys = [k for k, r in J["jobs"].items() if r["split"] in splits and r["version"] in FIRST and k in J["img"]]
    X = np.stack([J["img"][k] for k in keys]).astype(np.float32)
    y = np.array([int(J["jobs"][k]["version"] != "clean") for k in keys])
    groups = [f"{J['jobs'][k]['split']}|{J['jobs'][k]['item']}" for k in keys]
    oof = np.zeros(len(y))
    for a, b in _folds(y, groups, seed):
        oof[b] = E19.pipe(C_PROBE, X.shape[1], len(a)).fit(X[a], y[a]).decision_function(X[b])
    tau = float(np.quantile(oof[y == 0], 0.90))
    au = E19.auc(oof, y.astype(bool))
    return {"model": E19.pipe(C_PROBE, X.shape[1], len(y)).fit(X, y), "tau": tau, "oof_auroc": au, "used": bool(au >= PC_MIN_AUROC),
            "oof_by_key": dict(zip(keys, oof)), "train_clean_flag_rate": float((oof[y == 0] > tau).mean()),
            "train_damaged_flag_rate": float((oof[y == 1] > tau).mean())}


def flags_for(pc, J, keys, use_oof=False):
    """Photo-check flag per job key. use_oof: TRAIN keys use their out-of-fold score when they have one."""
    out = {}
    if not pc["used"]:
        return {k: False for k in keys}
    need = [k for k in keys if not (use_oof and k in pc["oof_by_key"]) and k in J["img"]]
    sc = dict(zip(need, _dec(pc["model"], np.stack([J["img"][k] for k in need])))) if need else {}
    for k in keys:
        s = pc["oof_by_key"][k] if (use_oof and k in pc["oof_by_key"]) else sc.get(k)
        out[k] = bool(s is not None and s > pc["tau"])
    return out


# ----------------------------------------------------------------------------- units and the decision
def units(T, J, S, wrong, flag, splits):
    """One unit per first photo (split, item, condition). Per unit: first-answer and best-candidate scores and labels on
    the first photo and on the matching new photo, the flag, candidate counts and the ceilings."""
    groups = sorted({(r["split"], r["item"]) for r in J["jobs"].values() if r["split"] in splits})
    INF = np.inf
    U = {k: [] for k in ("q", "item", "split", "cond", "sf0", "wf0", "sfm", "wfm", "flag", "sn0", "wn0", "snm", "wnm",
                         "ncf", "ncn", "ceil_f", "ceil_fn", "fail_f", "fkey", "nkey")}

    def job(key):
        idx = [i for i in J["cands"].get(key, []) if T["ok"][i] and T["labeled"][i]]
        if not idx or T["ci"][idx[0]] != 0:
            first = None
        else:
            first = idx[0]
        if not idx:
            return INF, True, INF, True, 0, False, first is None
        s0, w0 = (S[first], bool(wrong[first])) if first is not None else (INF, True)
        m = idx[int(np.argmin(S[idx]))]
        return s0, w0, float(S[m]), bool(wrong[m]), len(idx), bool((~wrong[idx]).any()), first is None

    for sp, it in groups:
        for c in (["clean"] if sp == "partA" else FIRST):
            fk, nk = f"{sp}|{it}|{c}", f"{sp}|{it}|{NEW[c]}"
            if fk not in J["jobs"]:
                continue
            sf0, wf0, sfm, wfm, ncf, cf, ff = job(fk)
            sn0, wn0, snm, wnm, ncn, cn, _ = job(nk)
            for k_, v_ in (("q", f"{sp}|{it}"), ("item", it), ("split", sp), ("cond", c), ("sf0", sf0), ("wf0", wf0), ("sfm", sfm),
                           ("wfm", wfm), ("flag", bool(flag.get(fk, False))), ("sn0", sn0), ("wn0", wn0), ("snm", snm), ("wnm", wnm),
                           ("ncf", ncf), ("ncn", ncn), ("ceil_f", cf), ("ceil_fn", cf or cn), ("fail_f", ff), ("fkey", fk), ("nkey", nk)):
                U[k_].append(v_)
    return {k: (np.array(v) if k not in ("q", "split", "cond", "fkey", "nkey") else v) for k, v in U.items()}


def policy(U, t, reanswer=True):
    """Pre-declaration §4. Returns path per unit ("first", "new", "new_re", "re", "none"), wrong (bool), request (bool)."""
    n = len(U["sf0"])
    path = np.full(n, "none", dtype=object); wr = np.zeros(n, bool); req = np.zeros(n, bool)
    a1 = U["sf0"] <= t
    path[a1] = "first"; wr[a1] = U["wf0"][a1]
    rest = ~a1
    fl = rest & U["flag"]
    req[fl] = True
    a2 = fl & (U["sn0"] <= t)
    path[a2] = "new"; wr[a2] = U["wn0"][a2]
    if reanswer:
        a3 = fl & ~a2 & (U["snm"] <= t)
        path[a3] = "new_re"; wr[a3] = U["wnm"][a3]
        a4 = rest & ~U["flag"] & (U["sfm"] <= t)
        path[a4] = "re"; wr[a4] = U["wfm"][a4]
    return path, wr, req


def certify(U, grid, reanswer=True, alpha=ALPHA, delta=DELTA):
    """Fixed-sequence Learn then Test on the policy itself: H_lambda: risk > alpha, in increasing lambda."""
    chosen, trace = -np.inf, []
    for lam in np.sort(np.asarray(grid, float)):
        path, wr, _ = policy(U, lam, reanswer)
        ans = path != "none"
        n, k = int(ans.sum()), int((wr & ans).sum())
        p = float(binom.cdf(k, n, alpha)) if n else 0.0
        trace.append({"lam": float(lam), "answered": n, "wrong": k, "p": p})
        if n and p > delta:
            break
        chosen = float(lam)
    return chosen, trace


def per100(path, wr, req):
    n = len(path)
    ans = path != "none"
    d = {f"right_{p}": 100 * float((ans & ~wr & (path == p)).sum()) / n for p in PATHS}
    d["right"] = sum(d[f"right_{p}"] for p in PATHS)
    d["wrong"] = 100 * float((ans & wr).sum()) / n
    d["none"] = 100 * float((~ans).sum()) / n
    d["answered"] = 100 * float(ans.mean())
    d["requests"] = 100 * float(req.sum()) / n
    d["reanswered"] = 100 * float(np.isin(path, ["re", "new_re"]).sum()) / n
    d["error_rate"] = 100 * float(wr[ans].mean()) if ans.any() else None
    return d


def k20_policy(sf0, wf0, sn0, wn0, flag, t):
    """K20's DAU-VLM: first answer if S <= t; else, if flagged, the new photo's first answer if S <= t; else nothing."""
    path = np.full(len(sf0), "none", dtype=object); wr = np.zeros(len(sf0), bool); req = np.zeros(len(sf0), bool)
    a1 = sf0 <= t; path[a1] = "first"; wr[a1] = wf0[a1]
    fl = ~a1 & flag; req[fl] = True
    a2 = fl & (sn0 <= t); path[a2] = "new"; wr[a2] = wn0[a2]
    return path, wr, req


# ----------------------------------------------------------------------------- tests
def paired(q, a, b, bidx):
    """Paired bootstrap over questions of the per-unit difference a - b (units of a question move together)."""
    uq, inv = np.unique(np.asarray(q), return_inverse=True)
    dsum = np.bincount(inv, weights=np.asarray(a, float) - np.asarray(b, float), minlength=len(uq))
    cnt = np.bincount(inv, minlength=len(uq)).astype(float)
    idx = bidx if bidx.shape[1] == len(uq) else D._boot_idx(len(uq), bidx.shape[0])
    v = dsum[idx].sum(1) / cnt[idx].sum(1)
    point = float(dsum.sum() / cnt.sum())
    ci = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"delta_per100": point, "ci95": ci, "p_one_sided": float((v <= 0).mean()), "verdict": E19.verdict(point, ci)}


def error_test(path, wr):
    ans = path != "none"
    k, n = int((wr & ans).sum()), int(ans.sum())
    w = E19.QL.wilson(k, n)
    return {"wrong": k, "answered": n, "error_rate": 100 * k / n if n else None, "wilson95": [100 * w[0], 100 * w[1]] if n else None,
            "verdict": ("kept" if n and w[1] <= ALPHA + 1e-12 else "kept (point only)" if n and k / n <= ALPHA + 1e-12 else "broken")}


def compare(q, v2, k20, b, names):
    """v2, k20: (path, wrong, request) per unit. Returns the right / answered / error tests with Holm over the first two."""
    bidx = D._boot_idx(len(set(q)), b)
    r2 = 100 * ((v2[0] != "none") & ~v2[1]); r0 = 100 * ((k20[0] != "none") & ~k20[1])
    a2 = 100 * (v2[0] != "none"); a0 = 100 * (k20[0] != "none")
    T = {names[0]: paired(q, r2, r0, bidx), names[1]: paired(q, a2, a0, bidx), names[2]: error_test(v2[0], v2[1])}
    T["holm"] = K.holm({names[0]: T[names[0]]["p_one_sided"], names[1]: T[names[1]]["p_one_sided"]})
    for h in names[:2]:
        T[h]["final"] = ("supported" if T[h]["verdict"] == "supported" and T["holm"][h]
                         else "supported by the CI, not after Holm" if T[h]["verdict"] == "supported" else T[h]["verdict"])
    return T


def adoption(tb, tf):
    ok = (tb["K21-H1"]["final"] == "supported" and tb["K21-H3"]["verdict"] != "broken" and tf["K21-C1"]["delta_per100"] > 0)
    return {"adopt_v2": bool(ok), "rule": "K21-H1 supported after Holm AND K21-H3 not broken AND K21-C1 point > 0",
            "H1": tb["K21-H1"]["final"], "H3": tb["K21-H3"]["verdict"], "C1_point": tf["K21-C1"]["delta_per100"]}


# ----------------------------------------------------------------------------- K20 comparisons
def k20_cases(path=FALLBACK / "report" / "K20_cases.csv"):
    """Frozen K20 decisions on TEST-B: {(item, condition): (path, wrong, request)}."""
    out = {}
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        o = r["dau_outcome"]
        p = {"right_first": "first", "right_new": "new", "none": "none"}.get(o)
        if o == "wrong":
            p = "new" if r["dau_request"] == "1" else "first"
        out[(int(r["item"]), r["condition"])] = (p, o == "wrong", r["dau_request"] == "1")
    return out


def k20_fit(k20_dir, label="lave", loaded=None):
    rows, hid, img = loaded or K20E.load(k20_dir)
    tr = K20E.arrays(rows, hid, img, lambda r: r["split"] in ("fresh", "partA"), label)
    fit = K20E.fit_dauvlm(tr)
    pc = K20E.fit_photo_check(rows, img)
    return {"fit": fit, "pc": pc, "use_pc": bool(pc["oof_auroc"] >= PC_MIN_AUROC), "t": fit["t"]}


def k20_on_k21(kf, T, J, U, label="lave"):
    """K20's frozen fit applied to K21's first-answer features (layer 20, s1_tf, ve, q, layer-8 image mean)."""
    keys = sorted(set(U["fkey"]) | set(U["nkey"]))
    keys = [k for k in keys if k in J["cands"] and T["ci"][J["cands"][k][0]] == 0 and T["ok"][J["cands"][k][0]] and k in J["img"]]
    i0 = [J["cands"][k][0] for k in keys]
    jr = [J["jobs"][k] for k in keys]
    d = {"X": T["H"][i0, L20, :].astype(np.float32), "s1_tf": T["s1"][i0], "ve": E19._num([r.get("ve") for r in jr]),
         "q": E19._num([r.get("q") for r in jr])}
    S = dict(zip(keys, K20E.score(kf["fit"], d) if keys else []))
    W = dict(zip(keys, (T["wrong"] if label == "lave" else T["wrong_vqa"])[i0]))
    fl = (kf["pc"]["model"].decision_function(np.stack([J["img"][k] for k in keys]).astype(np.float32)) > kf["pc"]["tau"]) if (kf["use_pc"] and keys) else np.zeros(len(keys), bool)
    F = dict(zip(keys, fl))
    g = lambda m, k, dflt: m.get(k, dflt)  # noqa: E731
    sf0 = np.array([g(S, k, np.inf) for k in U["fkey"]]); wf0 = np.array([bool(g(W, k, True)) for k in U["fkey"]])
    sn0 = np.array([g(S, k, np.inf) for k in U["nkey"]]); wn0 = np.array([bool(g(W, k, True)) for k in U["nkey"]])
    flag = np.array([bool(g(F, k, False)) for k in U["fkey"]])
    return k20_policy(sf0, wf0, sn0, wn0, flag, kf["t"]), {"S": S, "flag": F}


# ----------------------------------------------------------------------------- evaluation
def stops(T, J, train_jobs_min=MIN_TRAIN, expected_test=None):
    test_jobs = [r for r in J["jobs"].values() if r["split"] in (TESTB, TESTF)]
    if expected_test is not None and len(test_jobs) < expected_test:
        return f"TEST incomplete: {len(test_jobs)} of {expected_test} question-versions done: resume"
    bad = [T["ckey"][i] for i in range(len(T["key"])) if T["split"][i] in (TESTB, TESTF)
           and (not T["has_h"][i] or (T["finite"][i] and not T["labeled"][i]))]
    if bad:
        return f"{len(bad)} TEST candidates lack features or a label (e.g. {bad[:3]}): resume"
    if any(J["cands"].get(k) is None for k, r in J["jobs"].items() if r["split"] in (TESTB, TESTF) and "failed" not in r):
        return "a TEST question-version has no candidates: resume"
    ntr = sum(1 for r in J["jobs"].values() if r["split"] in TRAIN_SPLITS and "failed" not in r)
    if ntr < train_jobs_min:
        return f"only {ntr} TRAIN question-versions (< {train_jobs_min}): resume"
    return None


def evaluate(T, J, k20b, k20f, b=D.B, label="lave", expected_test=None, min_train=MIN_TRAIN):
    """k20b: {(item, cond): (path, wrong, request)} on TEST-B; k20f: callable(U) -> (path, wrong, request) on TEST-fresh."""
    st = stops(T, J, min_train, expected_test)
    if st:
        return {"stop": st}
    W = T["wrong"] if label == "lave" else T["wrong_vqa"]
    is_tr = np.array([s in TRAIN_SPLITS for s in T["split"]]) & T["ok"] & T["labeled"]
    is_te = np.array([s in (TESTB, TESTF) for s in T["split"]]) & T["ok"] & T["labeled"]
    tri = np.where(is_tr)[0]
    fit = fit_s2(T["H"][tri], T["s1"][tri], W[tri], [T["group"][i] for i in tri])
    S = np.full(len(T["key"]), np.inf)
    S[tri] = fit["oof"]
    tei = np.where(is_te)[0]
    S[tei] = score_s2(fit, T["H"][tei], T["s1"][tei])
    pc = fit_pc(J)
    tr_jobs = [k for k, r in J["jobs"].items() if r["split"] in TRAIN_SPLITS]
    te_jobs = [k for k, r in J["jobs"].items() if r["split"] in (TESTB, TESTF)]
    flag = {**flags_for(pc, J, tr_jobs, use_oof=True), **flags_for(pc, J, te_jobs)}
    # TRAIN: collapse check, certification, stop rule
    trj = [r for r in J["jobs"].values() if r["split"] in TRAIN_SPLITS and "failed" not in r]
    two = float(np.mean([r.get("n_cands", 0) >= 2 for r in trj])) if trj else 0.0
    collapsed = two < COLLAPSE
    first_tr = [i for i in tri if T["ci"][i] == 0]
    grid = np.quantile(S[first_tr], GRID_LEVELS)
    Utr = units(T, J, S, W, flag, TRAIN_SPLITS)
    t_no, tr_no = certify(Utr, grid, reanswer=False)
    t_re, tr_re = certify(Utr, grid, reanswer=True)
    p_no, p_re = per100(*policy(Utr, t_no, False)), per100(*policy(Utr, t_re, True))
    gain = p_re["right"] - p_no["right"]
    use_re = (not collapsed) and gain >= STOP_GAIN
    t = t_re if use_re else t_no
    rep = {"label": label, "n_train_candidates": fit["n"], "train_error": fit["train_error"], "train_oof_auroc_S2": fit["oof_auroc"],
           "train_oof_auroc_layers": dict(zip(map(str, LAYERS), fit["oof_auroc_layers"])),
           "train_oof_auroc_first_answers": E19.auc(S[first_tr], W[first_tr]),
           "photo_check": {k: v for k, v in pc.items() if k not in ("model", "oof_by_key")},
           "two_plus_candidates_train": two, "sampling_collapsed": collapsed,
           "train_units": len(Utr["sf0"]),
           "stop_rule": {"t_without": t_no, "t_with": t_re, "train_without": p_no, "train_with": p_re, "gain_right_per100": gain,
                         "reanswer_used": use_re, "threshold": STOP_GAIN},
           "t": t, "reanswer": use_re, "ltt_trace_with": tr_re[-3:], "ltt_trace_without": tr_no[-3:]}
    # TEST
    out_units = {}
    for name, sp, tests in (("TEST-B", TESTB, ("K21-H1", "K21-H2", "K21-H3")), ("TEST-fresh", TESTF, ("K21-C1", "K21-C2", "K21-C3"))):
        U = units(T, J, S, W, flag, (sp,))
        if not len(U["sf0"]):
            rep[name] = {"stop": "no units"}; continue
        v2 = policy(U, t, use_re)
        if sp == TESTB:
            k0 = [k20b.get((int(i), c)) for i, c in zip(U["item"], U["cond"])]
            if any(x is None for x in k0):
                return {"stop": f"{sum(x is None for x in k0)} TEST-B units have no K20 decision"}
            k20 = (np.array([x[0] for x in k0], dtype=object), np.array([x[1] for x in k0]), np.array([x[2] for x in k0]))
        else:
            k20 = k20f(U)
        plain = (np.full(len(U["sf0"]), "first", dtype=object), U["wf0"].copy(), np.zeros(len(U["sf0"]), bool))
        R = {"questions": len(set(U["q"])), "units": len(U["sf0"]), "failed_first_photos": int(U["fail_f"].sum())}
        R["per_condition"] = {}
        for c in FIRST:
            m = np.array([x == c for x in U["cond"]])
            R["per_condition"][c] = {"v2": per100(*(a[m] for a in v2)), "k20": per100(*(a[m] for a in k20)),
                                     "plain": per100(*(a[m] for a in plain)),
                                     "ceiling_first_photo": 100 * float(U["ceil_f"][m].mean()),
                                     "ceiling_first_or_new": 100 * float(U["ceil_fn"][m].mean()),
                                     "photo_check_flag_rate": 100 * float(U["flag"][m].mean())}
        R["pooled"] = {"v2": per100(*v2), "k20": per100(*k20), "plain": per100(*plain),
                       "ceiling_first_photo": 100 * float(U["ceil_f"].mean()), "ceiling_first_or_new": 100 * float(U["ceil_fn"].mean())}
        R["tests"] = compare(U["q"], v2, k20, b, tests)
        ti = [i for i in tei if T["split"][i] == sp]
        f0 = [i for i in ti if T["ci"][i] == 0]
        R["auroc_S2_first_answers"] = E19.auc(S[f0], W[f0]); R["auroc_S2_all_candidates"] = E19.auc(S[ti], W[ti])
        R["mean_candidates"] = float(np.mean(U["ncf"]))
        rep[name] = R
        out_units[name] = (U, v2, k20)
    if "tests" in rep.get("TEST-B", {}) and "tests" in rep.get("TEST-fresh", {}):
        rep["adoption"] = adoption(rep["TEST-B"]["tests"], rep["TEST-fresh"]["tests"])
    rep["_units"] = out_units
    rep["_S"] = S
    return rep


# ----------------------------------------------------------------------------- times (descriptive)
def times(U, v2, metas, k20_meta, reanswer):
    med = lambda k: float(np.median([m[k] for m in metas if m.get(k) is not None])) if any(m.get(k) is not None for m in metas) else None  # noqa: E731
    g, c, s = med("sec_gen"), med("sec_check"), med("sec_samples")
    if None in (g, c, s):
        return None
    path = v2[0]
    sec = np.full(len(path), g + c)
    asked = v2[2]
    sec[asked] += g + c
    if reanswer:
        tried_new = asked & np.isin(path, ["new_re", "none"])
        sec[tried_new] += s + c * np.maximum(U["ncn"][tried_new] - 1, 0)
        tried_first = ~asked & (path != "first")
        sec[tried_first] += s + c * np.maximum(U["ncf"][tried_first] - 1, 0)
    k20 = None
    if k20_meta:
        k20 = {"sec_first_photo": sum(k20_meta.get(k, 0) for k in ("sec_gen", "sec_photo", "sec_blank", "sec_q"))}
    return {"median_sec_gen": g, "median_sec_check": c, "median_sec_samples": s, "v2_mean_sec_per_unit": float(sec.mean()), "k20": k20,
            "note": "per-pass medians measured on Kaggle; per-unit seconds composed from them (sampling and candidate checks "
                    "counted only where the policy re-answers or tries to)"}


# ----------------------------------------------------------------------------- driver
def sanity(T, J, k20_loaded, kf, U, k20b):
    rows, hid, _ = k20_loaded
    k20k = {r["key"]: r for r in rows if r["split"] == TESTB}
    d_h, d_s = [], []
    for k, r in k20k.items():
        idx = J["cands"].get(k)
        if not idx or k not in hid or T["ci"][idx[0]] != 0:
            continue
        d_h.append(float(np.median(np.abs(T["H"][idx[0], L20].astype(np.float32) - hid[k]))))
        if r.get("s1_tf") is not None and np.isfinite(T["s1"][idx[0]]):
            d_s.append(abs(float(T["s1"][idx[0]]) - float(r["s1_tf"])))
    (p, w, q), _ = k20_on_k21(kf, T, J, U)
    agree = np.mean([(p[n] == k20b[(int(i), c)][0]) and (bool(w[n]) == bool(k20b[(int(i), c)][1]))
                     for n, (i, c) in enumerate(zip(U["item"], U["cond"]))])
    return {"testB_layer20_median_abs_diff_median": float(np.median(d_h)) if d_h else None, "testB_layer20_compared": len(d_h),
            "testB_s1_tf_abs_diff_median": float(np.median(d_s)) if d_s else None,
            "testB_s1_tf_abs_diff_max": float(np.max(d_s)) if d_s else None,
            "k20_refit_t": kf["t"], "k20_refit_on_k21_features_agrees_with_K20_cases": float(agree)}


def strip(rep):
    return {k: v for k, v in rep.items() if not k.startswith("_")}


def run_all(out_dir, k21_root, k20_dir=INNOV / "K20_outputs", b=D.B, expected=273 * 7 + 545 * 7, min_train=MIN_TRAIN):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    parts = {p: load_part(Path(k21_root) / p) for p in PARTS}
    k20_loaded = K20E.load(k20_dir)
    stored = {r["key"]: r["lab"] for r in k20_loaded[0] if r["lab"] is not None}
    T, J = build(parts, stored)
    for p in parts.values():
        p["hid"].clear()
    k20b = k20_cases()
    kf = k20_fit(k20_dir, "lave", k20_loaded)
    rep = evaluate(T, J, k20b, lambda U: k20_on_k21(kf, T, J, U)[0], b, "lave", expected, min_train)
    if "stop" in rep:
        (out_dir / "K21_report.json").write_text(json.dumps(rep, indent=1)); print(rep["stop"]); return rep
    Ub = rep["_units"]["TEST-B"][0]
    rep["sanity"] = sanity(T, J, k20_loaded, kf, Ub, k20b)
    k20m = _json(Path(k20_dir) / "k20_meta.json") if (Path(k20_dir) / "k20_meta.json").exists() else None
    rep["times"] = {n: times(rep["_units"][n][0], rep["_units"][n][1], [p["meta"] for p in parts.values()], k20m, rep["reanswer"])
                    for n in ("TEST-B", "TEST-fresh")}
    rep["run_facts"] = {p: parts[p]["meta"] for p in PARTS}
    # VQA-accuracy reading (descriptive): v2 refitted on the VQA label; K20 refitted on the VQA label, both on K21 features
    kfv = k20_fit(k20_dir, "vqa", k20_loaded)
    (pb, wb, qb), _ = k20_on_k21(kfv, T, J, Ub, "vqa")
    k20b_v = {(int(i), c): (pb[n], bool(wb[n]), bool(qb[n])) for n, (i, c) in enumerate(zip(Ub["item"], Ub["cond"]))}
    vq = evaluate(T, J, k20b_v, lambda U: k20_on_k21(kfv, T, J, U, "vqa")[0], b, "vqa", expected, min_train)
    rep["vqa_label"] = {"note": "VQA-accuracy label (right if >= 2 annotators match); S2, photo check, cutoff and K20 all refitted "
                                "on this label; K20 applied to K21's features on both TEST sets", **strip(vq)} if "stop" not in vq else vq
    write_cases(out_dir, rep, T, J)
    (out_dir / "K21_report.json").write_text(json.dumps(strip(rep), indent=1, default=float))
    (out_dir / "K21_report.md").write_text(report_md(strip(rep)))
    print((out_dir / "K21_report.md").read_text())
    return rep


def write_cases(out_dir, rep, T, J):
    with open(out_dir / "K21_cases.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["set", "item", "condition", "flag", "S2_first", "wrong_first", "S2_best_first", "wrong_best_first", "S2_new",
                    "wrong_new", "S2_best_new", "wrong_best_new", "n_cands_first", "v2_path", "v2_wrong", "v2_request",
                    "k20_path", "k20_wrong", "k20_request"])
        for name, (U, v2, k20) in rep["_units"].items():
            for n in range(len(U["sf0"])):
                w.writerow([name, int(U["item"][n]), U["cond"][n], int(U["flag"][n]), f"{U['sf0'][n]:.4f}", int(U["wf0"][n]),
                            f"{U['sfm'][n]:.4f}", int(U["wfm"][n]), f"{U['sn0'][n]:.4f}", int(U["wn0"][n]), f"{U['snm'][n]:.4f}",
                            int(U["wnm"][n]), int(U["ncf"][n]), v2[0][n], int(v2[1][n]), int(v2[2][n]), k20[0][n], int(k20[1][n]), int(k20[2][n])])


def _f(x, d=1):
    return "–" if x is None else f"{x:.{d}f}"


def report_md(r):
    L = ["# K21 report: DAU-VLM v2 against the frozen K20 DAU-VLM", "",
         "Read by `docs/K21_DAUVLM_V2_PREDECLARATION.md`. All numbers *(measured)*. Per 100 = per 100 first photos "
         "(question × condition); error rate = wrong ÷ answered.", ""]
    sr = r["stop_rule"]
    L += ["## TRAIN (out of fold)", "",
          f"- S2 AUROC on all TRAIN candidates {_f(r['train_oof_auroc_S2'], 3)}; on first answers {_f(r['train_oof_auroc_first_answers'], 3)}; "
          f"layers {', '.join(f'{k}: {_f(v, 3)}' for k, v in r['train_oof_auroc_layers'].items())}.",
          f"- Two or more distinct candidates: {100 * r['two_plus_candidates_train']:.1f}% of TRAIN question-versions "
          f"({'collapsed' if r['sampling_collapsed'] else 'not collapsed'}).",
          f"- Photo check AUROC {_f(r['photo_check']['oof_auroc'], 3)} ({'used' if r['photo_check']['used'] else 'not used'}).",
          f"- Stop rule: right per 100 without re-answering {_f(sr['train_without']['right'])} (t {_f(sr['t_without'], 4)}), with "
          f"{_f(sr['train_with']['right'])} (t {_f(sr['t_with'], 4)}); gain {_f(sr['gain_right_per100'], 2)} → re-answering "
          f"**{'used' if sr['reanswer_used'] else 'not used'}**. Cutoff t = {_f(r['t'], 4)}.", ""]
    for name, tests in (("TEST-B", ("K21-H1", "K21-H2", "K21-H3")), ("TEST-fresh", ("K21-C1", "K21-C2", "K21-C3"))):
        R = r.get(name, {})
        if "tests" not in R:
            L += [f"## {name}: {R.get('stop')}", ""]; continue
        L += [f"## {name} ({R['questions']} questions × 4 conditions = {R['units']} first photos)", "",
              "| Condition | System | Right | (first / re-answer / new photo / new + re-answer) | Wrong | Not answered | New photos | Error rate |",
              "|---|---|---|---|---|---|---|---|"]
        for c in FIRST + ["pooled"]:
            P = R["per_condition"][c] if c != "pooled" else R["pooled"]
            for s, lab in (("plain", "Plain Qwen"), ("k20", "K20 DAU-VLM"), ("v2", "DAU-VLM v2")):
                d = P[s]
                L.append(f"| {c} | {lab} | {_f(d['right'])} | {_f(d['right_first'])} / {_f(d['right_re'])} / {_f(d['right_new'])} / "
                         f"{_f(d['right_new_re'])} | {_f(d['wrong'])} | {_f(d['none'])} | {_f(d['requests'])} | {_f(d['error_rate'])}% |")
        T = R["tests"]
        L += ["", f"Ceiling (any candidate right): first photo {_f(R['pooled']['ceiling_first_photo'])}, first or new photo "
              f"{_f(R['pooled']['ceiling_first_or_new'])} per 100. S2 AUROC: first answers {_f(R['auroc_S2_first_answers'], 3)}, all "
              f"candidates {_f(R['auroc_S2_all_candidates'], 3)}.", "",
              "| Test | v2 − K20 per 100 | 95% CI | one-sided p | Reading |", "|---|---|---|---|---|"]
        for h in tests[:2]:
            L.append(f"| {h} ({'right' if h.endswith('1') else 'answered'}) | {_f(T[h]['delta_per100'], 2)} | "
                     f"[{_f(T[h]['ci95'][0], 2)}, {_f(T[h]['ci95'][1], 2)}] | {T[h]['p_one_sided']:.4f} | {T[h]['final']} |")
        e = T[tests[2]]
        L += ["", f"{tests[2]}: v2 error {_f(e['error_rate'])}% ({e['wrong']}/{e['answered']}), Wilson 95% "
              f"[{_f(e['wilson95'][0])}, {_f(e['wilson95'][1])}] → **{e['verdict']}**.", ""]
    if "adoption" in r:
        a = r["adoption"]
        L += ["## Adoption rule", "", f"{a['rule']}: H1 {a['H1']}, H3 {a['H3']}, C1 point {_f(a['C1_point'], 2)} → "
              f"**{'v2 replaces K20' if a['adopt_v2'] else 'K20 stays the final system; v2 is reported as a tested extension'}**.", ""]
    if "sanity" in r:
        s = r["sanity"]
        L += ["## Sanity checks", "", f"- TEST-B, K21 vs K20 features for the same first answers: layer-20 median abs. diff "
              f"{_f(s['testB_layer20_median_abs_diff_median'], 4)} ({s['testB_layer20_compared']} versions); s1_tf median abs. diff "
              f"{_f(s['testB_s1_tf_abs_diff_median'], 4)} (max {_f(s['testB_s1_tf_abs_diff_max'], 4)}).",
              f"- K20 refit t {_f(s['k20_refit_t'], 4)}; K20's refit on K21 features matches K20_cases.csv on "
              f"{100 * s['k20_refit_on_k21_features_agrees_with_K20_cases']:.1f}% of TEST-B first photos.", ""]
    if r.get("vqa_label") and "TEST-B" in r["vqa_label"]:
        v = r["vqa_label"]
        L += ["## VQA-accuracy label (descriptive)", ""]
        for name in ("TEST-B", "TEST-fresh"):
            if "pooled" in v.get(name, {}):
                P = v[name]["pooled"]
                L.append(f"- {name}: v2 right {_f(P['v2']['right'])}, error {_f(P['v2']['error_rate'])}%; K20 right {_f(P['k20']['right'])}, "
                         f"error {_f(P['k20']['error_rate'])}%; plain right {_f(P['plain']['right'])} per 100.")
        L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    a = sys.argv[1:]
    bb = int(a[a.index("--b") + 1]) if "--b" in a else D.B
    k20 = Path(a[a.index("--k20") + 1]) if "--k20" in a else INNOV / "K20_outputs"
    run_all(a[0], a[1], k20, bb)
