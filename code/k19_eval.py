"""K19: self-diagnosis from the model's internal state, read by docs/K19_SELF_DIAGNOSIS_PREDECLARATION.md.

  python code/k19_eval.py <out_dir> <K19_outputs> <quality_labels_dir> [--b 10000]

TRAIN = K19 Part B (never-used VizWiz val photos); CAL = K16 + K17; TEST = K18 (544). Every probe, the stacker and
the problem detector are fitted on TRAIN only; the answer cutoff is certified on CAL; the tests are read once on TEST.
quality_labels_dir: any *.json lists of {"image", "flaws", "unrecognizable"} (the notebook's quality_val_rows.json
and/or data/vizwiz_quality/); only H3 and secondary 6 need them.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import decision_policy as D  # noqa: E402
import g2_eval as G  # noqa: E402
import innov_eval as IE  # noqa: E402
import k14_eval as K  # noqa: E402
import k18_eval as K18  # noqa: E402
import ql_eval as QL  # noqa: E402
import run_decision as R  # noqa: E402
import vizwiz_eval as VZ  # noqa: E402
from k06_vse_rep import labels as k06_labels  # noqa: E402

INNOV = ROOT / "results" / "innovation"
LAYERS = [8, 12, 16, 20, 24, 28]
POS = ["P", "A", "M"]
IMG_LAYERS = [0, 8, 16]
CS = [0.01, 0.1, 1.0]
SEED = 20261125
PCA_DIM = 64
MIN_TRAIN = 800
ALPHA = IE.ALPHA
BLUR_CATCH = 554 / 732                      # D2's measured blur hit rate on these photos (QL)
K18_COV, K18_RISK = 153 / 544, 23 / 153      # Uv-cal on K18, must be reproduced before any test
K18_3W_PRECISION = 0.614
FLAWS = ["BLR", "DRK", "FRM", "OBS"]


# ----------------------------------------------------------------------------- loading
def load_part(out_dir, part):
    out_dir = Path(out_dir)
    meta = {}
    for line in open(out_dir / f"meta_{part}.jsonl"):
        m = json.loads(line); meta[m["item"]] = m
    hid, img = {}, {}
    for s in sorted(out_dir.glob(f"hid_{part}_*.npz")):
        z = np.load(s); zh, zi = z["hid"], z["img"]                 # read each array once (a per-item z["hid"][k]
        for k, it in enumerate(z["items"].tolist()):                 # re-reads the shard and keeps it alive)
            hid[it], img[it] = zh[k].copy(), zi[k].copy()
        del zh, zi
    assert set(meta) == set(hid), f"part {part}: meta and shards cover different photos"
    return meta, hid, img


def train_set(out_dir, labels="lave"):
    meta, hid, img = load_part(out_dir, "B")
    judge = {j["item"]: j["score"] for j in json.load(open(Path(out_dir) / "judge_B.json"))}
    items = sorted(i for i, m in meta.items() if m.get("a0") is not None and m.get("finite") and i in judge)
    lab = [k06_labels(meta[i]["a0"], meta[i]["refs"], judge[i]) for i in items]
    wrong = np.array([(l["error"] if labels == "lave" else l["error_vqa"]) == 1 for l in lab])
    d = {"items": items, "wrong": wrong, "hid": np.stack([hid[i] for i in items]), "img": np.stack([img[i] for i in items]),
         "s1_tf": _num([meta[i]["s1_tf"] for i in items]), "ve": _num([meta[i]["ve"] for i in items]),
         "q": _num([meta[i]["q"] for i in items]), "unans": np.array([meta[i]["category"] == "unanswerable" for i in items]),
         "qid": [meta[i]["qid"] for i in items],
         "excluded": {"failed_or_nonfinite": sum(1 for m in meta.values() if m.get("a0") is None or not m.get("finite")),
                      "not_judged": sum(1 for i, m in meta.items() if m.get("a0") is not None and i not in judge)}}
    return d


def _num(v):
    return np.array([np.nan if x is None else float(x) for x in v], float)


def known_sets(out_dir, labels="lave"):
    """CAL (K16 + K17) and TEST (K18) as k18_eval loads them, with K19's features aligned to the same item order."""
    meta, hid, img = load_part(out_dir, "A")
    runs = {}
    for r in ("K16", "K17", "K18_scored"):
        d, t_frozen = K18.load(INNOV / r, labels)
        items = R.load_d02(INNOV / r, INNOV / r, "lave")[4]
        assert all(i in meta for i in items), f"{r}: K19 is missing photos"
        d = dict(d); d["items"] = list(items)
        d["hid"] = np.stack([hid[i] for i in items]); d["img"] = np.stack([img[i] for i in items])
        d["s1_tf"] = _num([meta[i]["s1_tf"] for i in items]); d["ve"] = _num([meta[i]["ve"] for i in items])
        d["finite"] = np.array([bool(meta[i]["finite"]) for i in items])
        d["qid"] = [meta[i]["qid"] for i in items]
        d["tf_gap"] = np.array([abs(meta[i]["s1_tf"] - meta[i]["mean_logp_stored"]) if meta[i]["n_answer"] else np.nan
                                for i in items])
        runs[r] = d
    cal = K18.concat(*[{k: v for k, v in runs[r].items() if k != "items" and k != "qid"} for r in ("K16", "K17")])
    cal["items"] = runs["K16"]["items"] + runs["K17"]["items"]; cal["qid"] = runs["K16"]["qid"] + runs["K17"]["qid"]
    return cal, runs["K18_scored"], t_frozen


# ----------------------------------------------------------------------------- models
def pipe(c, n_feat, n_rows):
    k = int(min(PCA_DIM, n_feat, n_rows - 1))
    return make_pipeline(StandardScaler(), PCA(k, random_state=SEED), LogisticRegression(C=c, max_iter=5000))


def cv_select(feats, y, choices, cs=CS, seed=SEED):
    """feats: name -> X. Returns (best (name, C), {(name, C): mean fold AUROC}, oof logits of the best)."""
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))
    scores, oofs = {}, {}
    for name in choices:
        X = feats(name)
        for c in cs:
            oof = np.zeros(len(y)); aucs = []
            for tr, te in folds:
                m = pipe(c, X.shape[1], len(tr)).fit(X[tr], y[tr])
                oof[te] = m.decision_function(X[te]); aucs.append(roc_auc_score(y[te], oof[te]))
            scores[(name, c)] = float(np.mean(aucs)); oofs[(name, c)] = oof
    best = max(scores, key=lambda k: (scores[k], -list(scores).index(k)))
    return best, scores, oofs[best]


def hid_feat(d, name):
    layer, pos = name
    return d["hid"][:, LAYERS.index(layer), POS.index(pos), :].astype(np.float32)


def img_feat(d, layer):
    return d["img"][:, IMG_LAYERS.index(layer), :].astype(np.float32)


def impute(v, ref):
    med = float(np.nanmedian(ref)); v = np.array(v, float); v[~np.isfinite(v)] = med
    return v


def stack_inputs(logit, d, ref):
    return np.column_stack([logit, impute(d["s1_tf"], ref["s1_tf"]), impute(d["ve"], ref["ve"]),
                            np.where(np.isfinite(d["q"]), d["q"], 0.5)])


def fit_self_diagnosis(tr, labels_key="wrong", choice=None):
    """Probe (CV-selected on TRAIN unless choice is given) + stacker S. Returns a dict of fitted parts."""
    y = tr[labels_key].astype(int)
    names = [(l, p) for l in LAYERS for p in POS]
    if choice is None:
        best, cvs, oof = cv_select(lambda n: hid_feat(tr, n), y, names)
    else:
        best, cvs, oof = cv_select(lambda n: hid_feat(tr, n), y, [choice[0]], cs=[choice[1]])
    (name, c) = best
    probe = pipe(c, hid_feat(tr, name).shape[1], len(y)).fit(hid_feat(tr, name), y)
    stack = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(stack_inputs(oof, tr, tr), y)
    return {"choice": best, "cv": cvs, "probe": probe, "stack": stack, "ref": {"s1_tf": tr["s1_tf"], "ve": tr["ve"]}}


def score_S(fit, d):
    logit = fit["probe"].decision_function(hid_feat(d, fit["choice"][0]))
    return fit["stack"].predict_proba(stack_inputs(logit, d, fit["ref"]))[:, 1]


def score_P(fit, d):
    return fit["probe"].predict_proba(hid_feat(d, fit["choice"][0]))[:, 1]


# ----------------------------------------------------------------------------- statistics
def auc(s, y):
    y = np.asarray(y, bool)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


def outcome(ans, right):
    return np.where(ans, np.where(right, 1, -1), 0)


def risk(o):
    a = o != 0
    return float((o[a] == -1).mean()) if a.any() else np.nan


def verdict(dlt, ci, better="up"):
    if ci[0] is None:
        return "not supported"
    if better == "up":
        return "supported" if ci[0] > 0 else "directional" if dlt > 0 else "not supported"
    return "supported" if ci[1] < 0 else "directional" if dlt < 0 else "not supported"


def boot(fn, idx):
    v = np.array([fn(k) for k in idx], float); v = v[~np.isnan(v)]
    return v, ([float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [None, None])


def per100(o):
    n = len(o)
    return {"right": 100 * float((o == 1).sum()) / n, "wrong": 100 * float((o == -1).sum()) / n,
            "not_answered": 100 * float((o == 0).sum()) / n}


# ----------------------------------------------------------------------------- problem detector (H3)
def flaw_masks(qids, lab):
    fl = {k: np.array([lab[q]["flaws"].get(k, 0) >= QL.VOTE for q in qids]) for k in QL.ALL_FLAWS}
    unrec = np.array([lab[q]["unrec"] for q in qids])
    damaged = fl["BLR"] | fl["DRK"] | fl["OBS"]
    clear = ~np.any(np.stack([fl[k] for k in QL.ALL_FLAWS]), 0) & (unrec <= 1)
    return fl, damaged, clear


def problem_detector(tr, lab):
    keep = [k for k, q in enumerate(tr["qid"]) if q in lab]
    qids = [tr["qid"][k] for k in keep]
    fl, damaged, clear = flaw_masks(qids, lab)
    fit_rows = np.array(keep)[damaged | clear]; y = damaged[damaged | clear].astype(int)
    sub = {"img": tr["img"][fit_rows]}
    best, cvs, oof = cv_select(lambda L: img_feat(sub, L), y, IMG_LAYERS)
    layer, c = best
    model = pipe(c, img_feat(sub, layer).shape[1], len(y)).fit(img_feat(sub, layer), y)
    # threshold from TRAIN's out-of-fold scores (the refitted model's in-sample scores would be optimistic)
    blur_fit = fl["BLR"][damaged | clear]
    tau = float(np.quantile(oof[blur_fit], 1 - BLUR_CATCH)) if blur_fit.any() else np.inf
    # flaw-type probes (secondary 6), same layer and C
    types = {}
    for f in FLAWS:
        yf = fl[f].astype(int)
        if 0 < yf.sum() < len(yf):
            types[f] = pipe(c, tr["img"].shape[-1], len(keep)).fit(img_feat({"img": tr["img"][keep]}, layer), yf)
    return {"choice": best, "cv": cvs, "model": model, "tau": tau, "types": types,
            "n_fit": int(len(y)), "n_fit_damaged": int(y.sum()), "n_train_blur": int(blur_fit.sum())}


def evaluate_h3(det, photos_img, photo_qids, lab, b, seed=QL.SEED):
    """photos_img: CAL+TEST image features; D2 recomputed on the same photos from the saved quality features."""
    found = [k for k, q in enumerate(photo_qids) if q in lab]
    qids = [photo_qids[k] for k in found]
    fl, damaged, clear = flaw_masks(qids, lab)
    layer = det["choice"][0]
    s_new = det["model"].decision_function(img_feat({"img": photos_img[found]}, layer))
    f_new = s_new >= det["tau"]
    ph = QL.load_photos()
    s_d2, f_d2 = QL.d2_scores(np.array([ph[q]["x"] for q in qids]))
    f_d2 = np.asarray(f_d2, bool)
    n = len(qids); idx = D._boot_idx(n, b, seed)

    def fa(flag, k):
        m = clear[k]
        return float(flag[k][m].mean()) if m.any() else np.nan
    dlt = fa(f_new, np.arange(n)) - fa(f_d2, np.arange(n))
    v, ci = boot(lambda k: fa(f_new, k) - fa(f_d2, k), idx)
    both = damaged | clear
    types = {f: auc(m.predict_proba(img_feat({"img": photos_img[found]}, layer))[:, 1], fl[f]) for f, m in det["types"].items()}
    return {"n_photos": n, "n_clear": int(clear.sum()), "n_damaged": int(damaged.sum()), "n_blur": int(fl["BLR"].sum()),
            "false_alarm_new": QL.rate(f_new, clear), "false_alarm_D2": QL.rate(f_d2, clear),
            "blur_hit_new": QL.rate(f_new, fl["BLR"]), "blur_hit_D2": QL.rate(f_d2, fl["BLR"]),
            "auc_new": auc(s_new[both], damaged[both]), "auc_D2": auc(np.asarray(s_d2)[both], damaged[both]),
            "flaw_type_auc": types,
            "H3": {"delta": dlt, "ci95": ci, "p_one_sided": float((v >= 0).mean()) if len(v) else 1.0,
                   "verdict": verdict(dlt, ci, better="down")}}


# ----------------------------------------------------------------------------- the analysis
def evaluate(out_dir, labels_dir, b=D.B, labels="lave"):
    tr = train_set(out_dir, labels)
    if len(tr["items"]) < MIN_TRAIN:
        return {"stop": f"only {len(tr['items'])} TRAIN photos (< {MIN_TRAIN}): resume the run"}
    cal, test, t_frozen = known_sets(out_dir, labels)
    wc, wt = ~np.asarray(cal["right"], bool), ~np.asarray(test["right"], bool)
    # baseline exactly as K18
    f = G.fit(cal, t_frozen)
    uv = K18.uv_scores(test, f); a_uv = uv <= f["t_v"]
    rep = {"labels": labels, "n_train": len(tr["items"]), "train_excluded": tr["excluded"], "n_cal": int(len(wc)),
           "n_test": int(len(wt)), "train_error_rate": float(tr["wrong"].mean()),
           "nonfinite_known": int((~cal["finite"]).sum() + (~test["finite"]).sum())}
    rep["baseline_check"] = {"coverage": float(a_uv.mean()), "risk": risk(outcome(a_uv, test["right"]))}
    if labels == "lave" and not (abs(a_uv.mean() - K18_COV) < 1e-9 and abs(rep["baseline_check"]["risk"] - K18_RISK) < 1e-9):
        rep["stop"] = "U_v does not reproduce K18 (coverage 0.281, risk 0.150): STOP and report"
        return rep

    fit = fit_self_diagnosis(tr)
    S_cal, S_test = score_S(fit, cal), score_S(fit, test)
    t_S = IE.ltt_cutoff(S_cal, wc); a_S = S_test <= t_S
    P_cal, P_test = score_P(fit, cal), score_P(fit, test)
    t_P = IE.ltt_cutoff(P_cal, wc); a_P = P_test <= t_P
    oS, oU, oP = outcome(a_S, test["right"]), outcome(a_uv, test["right"]), outcome(a_P, test["right"])
    n = len(wt); idx = D._boot_idx(n, b)
    T = {}
    d1 = float(a_S.mean() - a_uv.mean()); v1, c1 = boot(lambda k: float(a_S[k].mean() - a_uv[k].mean()), idx)
    rS = risk(oS); okS = (not np.isnan(rS)) and rS <= ALPHA + 1e-12
    T["K19-H1"] = {"delta": d1, "ci95": c1, "p_one_sided": float((v1 <= 0).mean()),
                   "risk_S": rS, "risk_S_wilson": QL.wilson(int((oS == -1).sum()), int((oS != 0).sum())),
                   "verdict": verdict(d1, c1) if okS or verdict(d1, c1) != "supported" else "not supported (limit broken)"}
    d2 = auc(S_test, wt) - auc(uv, wt); v2, c2 = boot(lambda k: auc(S_test[k], wt[k]) - auc(uv[k], wt[k]), idx)
    T["K19-H2"] = {"delta": d2, "auroc_S": auc(S_test, wt), "auroc_Uv": auc(uv, wt), "ci95": c2,
                   "p_one_sided": float((v2 <= 0).mean()), "verdict": verdict(d2, c2)}
    rep["self_diagnosis"] = {"probe_choice": {"layer": fit["choice"][0][0], "position": fit["choice"][0][1], "C": fit["choice"][1]},
                             "cv_auroc_best": fit["cv"][fit["choice"]], "t_S": t_S, "t_P": t_P,
                             "stack_coef": dict(zip(["probe_logit", "s1_tf", "ve", "q"],
                                                    fit["stack"][-1].coef_[0].round(4).tolist()))}
    rep["test"] = {name: {"coverage": float((o != 0).mean()), "risk": risk(o), "per100": per100(o)}
                   for name, o in (("plain", outcome(np.ones(n, bool), test["right"])), ("Uv", oU), ("S", oS), ("P", oP))}
    rep["test"]["P"]["auroc"] = auc(P_test, wt)

    # H3: problem detector
    lab = QL.load_labels(labels_dir) if labels_dir else {}
    n_lab_train = sum(q in lab for q in tr["qid"]) if lab else 0
    if lab and labels == "lave" and n_lab_train >= 200:
        det = problem_detector(tr, lab)
        photos_img = np.concatenate([cal["img"], test["img"]]); photo_qids = cal["qid"] + test["qid"]
        h3 = evaluate_h3(det, photos_img, photo_qids, lab, b)
        T["K19-H3"] = h3.pop("H3"); rep["problem_detector"] = {**h3, "choice": {"layer": det["choice"][0], "C": det["choice"][1]},
                                                              "tau": det["tau"], "n_fit": det["n_fit"],
                                                              "n_fit_damaged": det["n_fit_damaged"], "n_train_blur": det["n_train_blur"],
                                                              "train_photos_with_labels": sum(q in lab for q in tr["qid"])}
    else:
        T["K19-H3"] = {"verdict": (f"not run (quality labels for only {n_lab_train} TRAIN photos)" if labels == "lave"
                                   else "label-independent (see LAVE run)"),
                       "p_one_sided": 1.0}
    ps = {h: T[h]["p_one_sided"] for h in ("K19-H1", "K19-H2", "K19-H3")}
    T["holm"] = K.holm(ps)
    rep["tests"] = T

    if labels != "lave":
        return rep
    # ---------------------------------------------------------------- secondary (descriptive)
    sec = {}
    # 1. same data as U_v: probe choice fixed, everything refitted on CAL with out-of-fold scores
    calx = {**cal, "wrong": wc}
    yc = wc.astype(int); name, c = fit["choice"]
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.zeros(len(yc)), yc))
    oof = np.zeros(len(yc))
    for trn, te in folds:
        oof[te] = pipe(c, hid_feat(cal, name).shape[1], len(trn)).fit(hid_feat(cal, name)[trn], yc[trn]).decision_function(hid_feat(cal, name)[te])
    Xs = stack_inputs(oof, calx, calx)
    S_oof = D.oof_scores(Xs, yc, D.SPLIT_SEED); t_c = IE.ltt_cutoff(S_oof, wc)
    probe_c = pipe(c, hid_feat(cal, name).shape[1], len(yc)).fit(hid_feat(cal, name), yc)
    st_c = D._fit(Xs, yc, D.SPLIT_SEED)
    S_c = st_c.predict_proba(stack_inputs(probe_c.decision_function(hid_feat(test, name)), test, calx))[:, 1]
    a_c = S_c <= t_c
    sec["S_fitted_on_CAL_only"] = {"coverage": float(a_c.mean()), "risk": risk(outcome(a_c, test["right"])),
                                   "auroc": auc(S_c, wt), "coverage_minus_Uv": float(a_c.mean() - a_uv.mean())}
    # 3. which layer knows
    sel_c = fit["choice"][1]; curve = {}
    for L in LAYERS:
        for p in POS:
            m = pipe(sel_c, hid_feat(tr, (L, p)).shape[1], len(tr["wrong"])).fit(hid_feat(tr, (L, p)), tr["wrong"].astype(int))
            curve[f"{L}-{p}"] = {"cv_train": fit["cv"][((L, p), sel_c)], "test": auc(m.decision_function(hid_feat(test, (L, p))), wt)}
    sec["layer_curve"] = curve
    # 4. visual evidence alone
    ve_t = impute(test["ve"], tr["ve"])
    sec["visual_evidence"] = {"auroc_wrong_test": auc(-ve_t, wt), "auroc_unans_test": auc(-ve_t, test["unans"]),
                              "auroc_wrong_train": auc(-impute(tr["ve"], tr["ve"]), tr["wrong"]),
                              "mean_ve_unans": float(np.mean(ve_t[np.asarray(test["unans"], bool)])),
                              "mean_ve_answerable": float(np.mean(ve_t[~np.asarray(test["unans"], bool)]))}
    # 5. three-action version with an answerability probe
    afit = fit_self_diagnosis(tr, labels_key="unans")
    p_un = afit["probe"].predict_proba(hid_feat(test, afit["choice"][0]))[:, 1]
    act = np.where(a_S, 0, np.where(p_un >= 0.5, 1, 2)); req = act == 1; un = np.asarray(test["unans"], bool)
    sec["three_action"] = {"answer": int((act == 0).sum()), "request": int(req.sum()), "abstain": int((act == 2).sum()),
                           "request_precision": float(un[req].mean()) if req.any() else None,
                           "K18_3W_precision": K18_3W_PRECISION, "unanswerable_share": float(un.mean()),
                           "unans_probe_auroc_test": auc(p_un, un),
                           "unans_probe_choice": {"layer": afit["choice"][0][0], "position": afit["choice"][0][1], "C": afit["choice"][1]}}
    # 7. VQA-accuracy label
    try:
        vq = evaluate(out_dir, None, b=b, labels="vqa")
        sec["vqa_label"] = {"tests": {h: vq["tests"][h] for h in ("K19-H1", "K19-H2") if h in vq.get("tests", {})},
                            "test": vq.get("test"), "baseline_check": vq.get("baseline_check")}
    except Exception as e:  # noqa: BLE001
        sec["vqa_label"] = {"error": repr(e)[:300]}
    # 8. cost and 9. teacher forcing
    mA = {json.loads(l)["item"]: json.loads(l) for l in open(Path(out_dir) / "meta_A.jsonl")}
    mB = {json.loads(l)["item"]: json.loads(l) for l in open(Path(out_dir) / "meta_B.jsonl")}
    sec["cost"] = {"passes_S": 3, "passes_P": 1, "passes_Uv_3way": 23,
                   "median_sec_photo_pass": float(np.median([m["sec_photo"] for m in mA.values()])),
                   "median_sec_blank_pass": float(np.median([m["sec_blank"] for m in mA.values()])),
                   "median_sec_generation": float(np.median([m["sec_gen"] for m in mB.values() if m.get("sec_gen") is not None])),
                   "median_sec_answerability": float(np.median([m["sec_q"] for m in mB.values() if m.get("sec_q") is not None]))}
    gaps = np.concatenate([cal["tf_gap"], test["tf_gap"]])
    sec["teacher_forcing"] = {"median_abs_gap": float(np.nanmedian(gaps)), "share_gap_over_0.05": float(np.nanmean(gaps > 0.05)),
                              "prefix_mismatches": int(sum(not m["prefix_ok"] for m in mA.values()))}
    rep["secondary"] = sec
    return rep


# ----------------------------------------------------------------------------- report
def report_md(r):
    if r.get("stop"):
        return f"# K19\n\n**STOPPED:** {r['stop']}\n"
    T = r["tests"]; f3 = lambda x: "–" if x is None or (isinstance(x, float) and x != x) else f"{x:.3f}"  # noqa: E731
    ci = lambda c: f"[{c[0]:+.3f}, {c[1]:+.3f}]" if c and c[0] is not None else "–"  # noqa: E731
    L = ["# K19: self-diagnosis from the model's internal state (real photos)", "",
         f"Rules: `docs/K19_SELF_DIAGNOSIS_PREDECLARATION.md`. TRAIN {r['n_train']} never-used VizWiz photos "
         f"(error rate {r['train_error_rate']:.3f}); CAL {r['n_cal']} (K16 + K17); TEST {r['n_test']} (K18). "
         f"Baseline check: U_v coverage {r['baseline_check']['coverage']:.3f}, risk {r['baseline_check']['risk']:.3f}.", "",
         "## Pre-declared tests", ""]
    h1, h2, h3 = T["K19-H1"], T["K19-H2"], T["K19-H3"]
    hz = lambda h: "rejected" if T["holm"].get(h) else "not rejected"  # noqa: E731
    L.append(f"- **K19-H1** coverage S − U_v: {h1['delta']:+.3f} {ci(h1['ci95'])}; S's risk {f3(h1['risk_S'])} "
             f"(Wilson {f3(h1['risk_S_wilson'][0])}–{f3(h1['risk_S_wilson'][1])}) → **{h1['verdict']}** (Holm: {hz('K19-H1')})")
    L.append(f"- **K19-H2** AUROC S − U_v: {h2['delta']:+.3f} {ci(h2['ci95'])} ({f3(h2['auroc_S'])} vs {f3(h2['auroc_Uv'])}) "
             f"→ **{h2['verdict']}** (Holm: {hz('K19-H2')})")
    if "delta" in h3:
        pdx = r["problem_detector"]
        L.append(f"- **K19-H3** false alarms on clear photos, new − D2: {h3['delta']:+.3f} {ci(h3['ci95'])} "
                 f"({pdx['false_alarm_new']['rate']:.3f} vs {pdx['false_alarm_D2']['rate']:.3f}) → **{h3['verdict']}** (Holm: {hz('K19-H3')})")
    else:
        L.append(f"- **K19-H3** {h3['verdict']}")
    L += ["", "## Per 100 TEST photos", "", "| Rule | right | wrong | not answered | coverage | risk |", "|---|---|---|---|---|---|"]
    for k, nm in (("plain", "Plain model"), ("Uv", "Today (U_v, 22 passes)"), ("S", "Self-diagnosis S (3 passes)"), ("P", "Probe only P (1 pass)")):
        t = r["test"][k]; p = t["per100"]
        L.append(f"| {nm} | {p['right']:.1f} | {p['wrong']:.1f} | {p['not_answered']:.1f} | {t['coverage']:.3f} | {f3(t['risk'])} |")
    sd = r["self_diagnosis"]
    L += ["", f"Selected probe: layer {sd['probe_choice']['layer']}, position {sd['probe_choice']['position']}, C {sd['probe_choice']['C']} "
          f"(TRAIN CV AUROC {sd['cv_auroc_best']:.3f}); stacker weights {sd['stack_coef']}; t_S {f3(sd['t_S'])}."]
    if "problem_detector" in r:
        p = r["problem_detector"]
        L += ["", "## Problem detector (real photos)", "",
              f"Layer {p['choice']['layer']}, C {p['choice']['C']}; fitted on {p['n_fit']} TRAIN photos ({p['n_fit_damaged']} damaged); "
              f"tau {p['tau']:.3f}. Test photos {p['n_photos']} ({p['n_clear']} clear, {p['n_damaged']} damaged, {p['n_blur']} blur).", "",
              f"| | new | D2 |", "|---|---|---|",
              f"| false alarms on clear | {p['false_alarm_new']['rate']:.3f} | {p['false_alarm_D2']['rate']:.3f} |",
              f"| blur caught | {p['blur_hit_new']['rate']:.3f} | {p['blur_hit_D2']['rate']:.3f} |",
              f"| AUC damaged vs clear | {f3(p['auc_new'])} | {f3(p['auc_D2'])} |", "",
              f"Flaw-type AUROC (secondary): {({k: round(v, 3) for k, v in p['flaw_type_auc'].items()})}"]
    if "secondary" in r:
        s = r["secondary"]
        L += ["", "## Secondary (descriptive)", "",
              f"1. S fitted on CAL only (same data as U_v): {s['S_fitted_on_CAL_only']}",
              f"4. Visual evidence: {s['visual_evidence']}",
              f"5. Three actions: {s['three_action']}",
              f"7. VQA-accuracy label: {json.dumps(s['vqa_label'].get('tests', s['vqa_label']))[:600]}",
              f"8. Cost: {s['cost']}", f"9. Teacher forcing: {s['teacher_forcing']}", "",
              "3. Which layer knows (AUROC: TRAIN CV / TEST):", "", "| layer | P | A | M |", "|---|---|---|---|"]
        for Lr in LAYERS:
            L.append(f"| {Lr} | " + " | ".join(f"{s['layer_curve'][f'{Lr}-{p}']['cv_train']:.3f} / {s['layer_curve'][f'{Lr}-{p}']['test']:.3f}" for p in POS) + " |")
    return "\n".join(L) + "\n"


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def main(argv):
    out, k19, qdir = Path(argv[0]), Path(argv[1]), (argv[2] if len(argv) > 2 and argv[2] != "-" else None)
    b = int(argv[argv.index("--b") + 1]) if "--b" in argv else D.B
    r = evaluate(k19, qdir, b=b)
    r.pop("cv", None)
    out.mkdir(parents=True, exist_ok=True)
    (out / "K19_report.json").write_text(json.dumps(_jsonable(r), indent=1))
    (out / "K19_report.md").write_text(report_md(r))
    print(report_md(r))


if __name__ == "__main__":
    main(sys.argv[1:])
