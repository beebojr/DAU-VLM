"""What uncertainty can and cannot decide, read by docs/research_gap/CANNOT_DECIDE_PREDECLARATION.md (sha eaa764c1fd42e9c8).

  python code/cannot_decide_eval.py extract <out_dir>     # builds unit records (no hypothesis is computed)
  python code/cannot_decide_eval.py analyse <out_dir>     # scored once
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k19_eval as E19  # noqa: E402
import k21_eval as E  # noqa: E402
import k22_eval as K22  # noqa: E402
from cal_amb_eval import norm as hnorm  # noqa: E402

INNOV = E.INNOV
T3 = 0.40546420952165296
SEED = 20261202
B = 10_000
DAM = ("blur", "occlude", "lowlight")
PRE_SHA = "eaa764c1fd42e9c8"


# ----------------------------------------------------------------------------- extraction helpers
def _ent(xs):
    c = Counter(xs); n = sum(c.values())
    return -sum(v / n * math.log(v / n) for v in c.values()) if n else float("nan")


def unit_extras(U, J, pc_score):
    vs, nc, img, pcs = [], [], [], []
    for fk in U["fkey"]:
        j = J["jobs"][fk]
        ans = [a for a in [K22._norm(j.get("a0"))] + [K22._norm(s) for s in j.get("samples", [])] if a]
        c = Counter(ans)
        vs.append(max(c.values()) / len(ans) if ans else 0.0); nc.append(len(c))
        img.append(np.asarray(J["img"][fk], np.float16)); pcs.append(pc_score.get(fk, np.nan))
    return np.array(vs), np.array(nc), np.stack(img), np.array(pcs, float)


def f3_records(T, J, W, splits):
    out = {k: [] for k in ("q", "cond", "top1_right", "set_right", "set_size", "v1", "agree", "qent", "hent")}
    for key, j in J["jobs"].items():
        if j["split"] not in splits or j["version"] not in E.FIRST:
            continue
        idx = [i for i in J["cands"].get(key, []) if T["ok"][i] and T["labeled"][i]]
        rf = J["refs"].get(f"{j['split']}|{j['item']}")
        if not idx or not rf:
            continue
        ans = [a for a in [K22._norm(j.get("a0"))] + [K22._norm(s) for s in j.get("samples", [])] if a]
        votes = [sum(a == K22._norm(T["text"][i]) for a in ans) for i in idx]
        order = sorted(range(len(idx)), key=lambda n: (-votes[n], int(T["ci"][idx[n]])))
        top2 = [idx[n] for n in order[:2]]
        hr = [hnorm(x) for x in rf]
        for k_, v_ in (("q", f"{j['split']}|{j['item']}"), ("cond", j["version"]), ("top1_right", not bool(W[top2[0]])),
                       ("set_right", any(not bool(W[i]) for i in top2)), ("set_size", len(top2)), ("v1", votes[order[0]]),
                       ("agree", max(hr.count(x) for x in set(hr)) / len(hr)), ("qent", _ent(ans)), ("hent", _ent(hr))):
            out[k_].append(v_)
    return {k: np.array(v) for k, v in out.items()}


def pc_scores(pc, J, keys_tr, keys_ev):
    sc = {k: pc["oof_by_key"][k] for k in keys_tr if k in pc["oof_by_key"]}
    need = [k for k in keys_ev if k in J["img"]]
    if need:
        sc.update(dict(zip(need, E._dec(pc["model"], np.stack([J["img"][k] for k in need])))))
    return sc


def pack(U, J, pcs, prefix, extra=None):
    vs, nc, img, ps = unit_extras(U, J, pcs)
    d = {f"{prefix}|{k}": np.asarray(U[k]) for k in ("q", "cond", "sf0", "wf0", "sfm", "wfm", "sn0", "wn0", "snm", "wnm", "flag", "ncf")}
    d.update({f"{prefix}|vshare": vs, f"{prefix}|ndist": nc, f"{prefix}|img": img, f"{prefix}|pc": ps})
    if extra:
        d.update({f"{prefix}|{k}": v for k, v in extra.items()})
    return d


def extract(out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = E.K20E.load(INNOV / "K20_outputs")[0]
    stored = {r["key"]: r["lab"] for r in rows if r["lab"] is not None}
    flat = {}
    # ---- K22 path: TRAIN + CONFIRM
    parts = {p: E.load_part(INNOV / "K21_outputs" / p) for p in ("train_k20set", "train_new")}
    parts.update({p: E.load_part(INNOV / "K22_outputs" / p) for p in K22.CONF})
    T, J = E.build(parts, stored)
    for p in parts.values():
        p["hid"].clear()
    W = T["wrong"]; X5 = K22.agreement(T, J)
    is_tr = np.array([s in E.TRAIN_SPLITS for s in T["split"]]) & T["ok"] & T["labeled"]
    is_ev = np.array([s in K22.CONF for s in T["split"]]) & T["ok"] & T["labeled"]
    tri, evi = np.where(is_tr)[0], np.where(is_ev)[0]
    fit2 = E.fit_s2(T["H"][tri], T["s1"][tri], W[tri], [T["group"][i] for i in tri])
    fit3 = K22.fit_s3(fit2, T["s1"][tri], X5[tri], W[tri], [T["group"][i] for i in tri])
    S3 = np.full(len(W), np.inf); S3[tri] = fit3["oof"]
    S3[evi] = K22.score_s3(fit2, fit3, T["H"][evi], T["s1"][evi], X5[evi])
    pc = E.fit_pc(J)
    trj = [k for k, r in J["jobs"].items() if r["split"] in E.TRAIN_SPLITS]
    evj = [k for k, r in J["jobs"].items() if r["split"] in K22.CONF]
    flag = {**E.flags_for(pc, J, trj, use_oof=True), **E.flags_for(pc, J, evj)}
    first_tr = [i for i in tri if T["ci"][i] == 0]
    t3, _ = K22.certify_safe(E.units(T, J, S3, W, flag, E.TRAIN_SPLITS), np.quantile(S3[first_tr], E.GRID_LEVELS))
    if abs(t3 - T3) > 1e-6:
        raise SystemExit(f"STOP: recomputed v3 cutoff {t3} != {T3}")
    pcs = pc_scores(pc, J, trj, evj)
    Utr = E.units(T, J, S3, W, flag, E.TRAIN_SPLITS); Ucf = E.units(T, J, S3, W, flag, K22.CONF)
    flat.update(pack(Utr, J, pcs, "TRAIN"))
    flat.update(pack(Ucf, J, pcs, "CONFIRM"))
    f3 = f3_records(T, J, W, K22.CONF)
    flat.update({f"F3CONFIRM|{k}": v for k, v in f3.items()})
    meta = {"t3": t3, "n_train_units": len(Utr["q"]), "n_confirm_units": len(Ucf["q"])}
    del T, J, parts, fit2, fit3
    # ---- K25 path: CONFIRM-4 (S3 and S5)
    import k25_eval as K25
    p4 = ("fresh4a", "fresh4b")
    P = {p: E.load_part(INNOV / "K21_outputs" / p) for p in ("train_k20set", "train_new")}
    P.update({p: E.load_part(INNOV / "K25_outputs" / p) for p in p4})
    T, J = E.build(P, stored)
    for p in P.values():
        p["hid"].clear()
    dirs = [INNOV / "K24_checker" / f"K24_checker_{p}_outputs" for p in ("train_k20set", "train_new")] + \
           [INNOV / "K25_checker" / f"K25_checker_{p}_outputs" for p in p4]
    chk = K25.load_checker_dirs(dirs)
    rep, units = K25.evaluate(T, J, chk, p4, 10, "lave")
    if "stop" in rep:
        raise SystemExit("STOP: " + rep["stop"])
    U3, U5 = units["U3"], units["U5"]
    pc4 = E.fit_pc(J)
    trj = [k for k, r in J["jobs"].items() if r["split"] in E.TRAIN_SPLITS]
    evj = [k for k, r in J["jobs"].items() if r["split"] in p4]
    pcs4 = pc_scores(pc4, J, trj, evj)
    flat.update(pack(U3, J, pcs4, "CONFIRM-4", {"sfm5": np.asarray(U5["sfm"]), "wfm5": np.asarray(U5["wfm"])}))
    f3 = f3_records(T, J, T["wrong"], p4)
    flat.update({f"F3CONFIRM-4|{k}": v for k, v in f3.items()})
    meta.update({"t3_k25": rep["t3"], "t5_k25": rep["t5"], "n_confirm4_units": len(U3["q"])})
    np.savez_compressed(out / "cd_records.npz", **flat)
    (out / "cd_records_meta.json").write_text(json.dumps(meta, indent=1))
    print(meta)


# ----------------------------------------------------------------------------- analysis
def auc(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def boot_idx(q, b=B, seed=SEED):
    rng = np.random.default_rng(seed)
    uq = np.array(sorted(set(q))); pos = {u: np.where(np.asarray(q) == u)[0] for u in uq}
    for _ in range(b):
        yield np.concatenate([pos[u] for u in rng.choice(uq, len(uq))])


def ci_auc(y, s, q):
    v = [auc(y[i], s[i]) for i in boot_idx(q)]
    v = [x for x in v if np.isfinite(x)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def ci_diff(y, s1, s2, q):
    v = []
    for i in boot_idx(q):
        a, b = auc(y[i], s2[i]), auc(y[i], s1[i])
        if np.isfinite(a) and np.isfinite(b):
            v.append(a - b)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def probe_fit(X, y):
    return E19.pipe(0.01, X.shape[1], len(y)).fit(X.astype(np.float32), y)


def oof_probe(X, y, q, k=5):
    rng = np.random.default_rng(SEED); uq = np.array(sorted(set(q))); f = {u: i % k for i, u in enumerate(rng.permutation(uq))}
    fold = np.array([f[u] for u in q]); o = np.zeros(len(y))
    for i in range(k):
        a, b_ = fold != i, fold == i
        o[b_] = probe_fit(X[a], y[a]).decision_function(X[b_].astype(np.float32))
    return o


def load_recs(out):
    z = np.load(Path(out) / "cd_records.npz", allow_pickle=True)
    R = {}
    for k in z.files:
        s, f = k.split("|", 1); R.setdefault(s, {})[f] = z[k]
    return R


def analyse(out_dir):
    out = Path(out_dir)
    R = load_recs(out)
    tr = R["TRAIN"]; dtr = np.isin(tr["cond"], DAM)
    rep = {"predeclaration_sha": PRE_SHA, "meta": json.loads((out / "cd_records_meta.json").read_text())}
    # models fitted on TRAIN
    y1tr = ~tr["wfm"][dtr]
    m_a = probe_fit(tr["img"][dtr], y1tr.astype(int))
    sub = dtr & tr["wfm"]
    y2tr = (~tr["wnm"][sub]).astype(int)
    m_i = probe_fit(tr["img"][sub], y2tr)
    i_oof = oof_probe(tr["img"][sub], y2tr, tr["q"][sub])
    conds = list(DAM)

    def comb_X(img_score, d, m):
        oh = np.column_stack([(d["cond"][m] == c).astype(float) for c in conds])
        return np.column_stack([img_score, d["sfm"][m], d["vshare"][m], d["ndist"][m], oh])
    m_iv = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(comb_X(i_oof, tr, sub), y2tr)
    rep["train"] = {"n_damaged": int(dtr.sum()), "n_first_wrong": int(sub.sum()), "recoverable_rate": float(y2tr.mean())}

    for name in ("CONFIRM", "CONFIRM-4"):
        d = R[name]; dm = np.isin(d["cond"], DAM)
        res = {}
        # ---- H1
        y = ~d["wfm"][dm]; q = d["q"][dm]
        sa = m_a.decision_function(d["img"][dm].astype(np.float32)); sd = -d["sfm"][dm]
        h1 = {"n": int(dm.sum()), "auroc_a_img": auc(y, sa), "auroc_d_S3": auc(y, sd), "auroc_photo_check": auc(y, -d["pc"][dm]),
              "ci_a": ci_auc(y, sa, q), "ci_d": ci_auc(y, sd, q)}
        h1["delta"] = h1["auroc_d_S3"] - h1["auroc_a_img"]; h1["delta_ci"] = ci_diff(y, sa, sd, q)
        h1["auroc_a_by_type"] = {c: auc(y[d["cond"][dm] == c], sa[d["cond"][dm] == c]) for c in DAM}
        h1["auroc_d_by_type"] = {c: auc(y[d["cond"][dm] == c], sd[d["cond"][dm] == c]) for c in DAM}
        h1["auroc_pc_by_type"] = {c: auc(y[d["cond"][dm] == c], -d["pc"][dm][d["cond"][dm] == c]) for c in DAM}
        if "sfm5" in d:
            y5 = ~d["wfm5"][dm]; h1["auroc_S5_desc"] = auc(y5, -d["sfm5"][dm])
        h1["holds"] = bool(h1["delta"] >= 0.05 and h1["delta_ci"][0] > 0 and all(v <= 0.62 for v in h1["auroc_a_by_type"].values()))
        res["H1"] = h1
        # ---- H2
        m2 = dm & d["wfm"]; y2 = ~d["wnm"][m2]; q2 = d["q"][m2]
        si = m_i.decision_function(d["img"][m2].astype(np.float32))
        siv = m_iv.decision_function(comb_X(si, d, m2))
        preds = {"i_img": si, "ii_neg_S3": -d["sfm"][m2], "iii_vshare": d["vshare"][m2], "iii_ndist": -d["ndist"][m2], "iv_combined": siv}
        h2 = {"n": int(m2.sum()), "recoverable_rate": float(y2.mean()), "auroc": {k: auc(y2, v) for k, v in preds.items()}}
        h2["ci_iv"] = ci_auc(y2, siv, q2)
        h2["auroc_iv_by_type"] = {c: auc(y2[d["cond"][m2] == c], siv[d["cond"][m2] == c]) for c in DAM}
        h2["recoverable_by_type"] = {c: float(y2[d["cond"][m2] == c].mean()) for c in DAM}
        h2["holds"] = bool(h2["auroc"]["iv_combined"] < 0.65 and h2["ci_iv"][1] < 0.70)
        res["H2"] = h2
        # ---- H3
        f = R[f"F3{name}"]
        amb, clr = f["agree"] <= 0.5, f["agree"] >= 0.8
        g = lambda m: 100 * (f["set_right"][m].mean() - f["top1_right"][m].mean())  # noqa: E731
        resc = (~f["top1_right"]) & f["set_right"]
        h3 = {"n": int(len(f["q"])), "top1_acc": 100 * f["top1_right"].mean(), "top2_cov": 100 * f["set_right"].mean(),
              "gain_all": g(np.ones(len(f["q"]), bool)), "gain_ambiguous": g(amb), "gain_clearcut": g(clr),
              "n_ambiguous": int(amb.sum()), "n_clearcut": int(clr.sum()),
              "share_amb_all": 100 * amb.mean(), "share_amb_rescued": 100 * amb[resc].mean(),
              "spearman_entropy_clear": float(spearmanr(f["qent"][f["cond"] == "clean"], f["hent"][f["cond"] == "clean"]).correlation),
              "spearman_entropy_all": float(spearmanr(f["qent"], f["hent"]).correlation)}
        h3["ratio"] = h3["gain_ambiguous"] / h3["gain_clearcut"] if h3["gain_clearcut"] > 0 else float("inf")
        h3["holds"] = bool(h3["gain_ambiguous"] < 1.5 * h3["gain_clearcut"] and h3["share_amb_rescued"] - h3["share_amb_all"] < 10)
        res["H3"] = h3
        # ---- D1, D2
        res["D1_right_per100"] = {c: {"best_first": 100 * float((~d["wfm"][d["cond"] == c]).mean()),
                                      "best_new": 100 * float((~d["wnm"][d["cond"] == c]).mean()),
                                      "plain_first": 100 * float((~d["wf0"][d["cond"] == c]).mean()),
                                      "plain_new": 100 * float((~d["wn0"][d["cond"] == c]).mean())} for c in DAM}
        clean_right = {qq: not w for qq, c, w in zip(d["q"], d["cond"], d["wf0"]) if c == "clean"}
        res["D2_survival"] = {c: 100 * float(np.mean([not w for qq, cc, w in zip(d["q"], d["cond"], d["wf0"]) if cc == c and clean_right.get(qq)]))
                              for c in DAM}
        rep[name] = res
    rep["verdict"] = {h: ("confirmed on both sets" if all(rep[s][h]["holds"] for s in ("CONFIRM", "CONFIRM-4")) else
                          "mixed" if any(rep[s][h]["holds"] for s in ("CONFIRM", "CONFIRM-4")) else "not confirmed")
                      for h in ("H1", "H2", "H3")}
    (out / "CD_report.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps(rep, indent=1, default=float))


if __name__ == "__main__":
    {"extract": extract, "analyse": analyse}[sys.argv[1]](sys.argv[2])
