"""Calibration and ambiguity of DAU-VLM v1-v4 (docs/CAL_AMB_V1-V4_PREDECLARATION.md, sha 3c284bff...).

Stage 1 (extract): rebuilds each version's scores and decisions with the frozen evaluators and saves, per first photo,
  the score / wrong mark of the answer the version would give, whether it answered, and plain Qwen's wrong mark.
    python code/cal_amb_eval.py extract22 <out_dir>        # K21 + K22 data: v1, v2, v3 on TEST-B, TEST-fresh, CONFIRM
    python code/cal_amb_eval.py extract25 <out_dir>        # K25 data: v3, v4 on CONFIRM-4
Stage 2 (analyse): ECE / Brier / gap with bootstrap, reliability plots, ambiguity tables.
    python code/cal_amb_eval.py analyse <out_dir>
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decision_policy as D  # noqa: E402
import k21_eval as E  # noqa: E402
import k22_eval as K22  # noqa: E402

INNOV = E.INNOV
FIRST = ["clean", "blur", "occlude", "lowlight"]
BOOT_SEED = 20261018
T_EXPECT = {"v1": 0.3171, "v2": K22.K21_T, "v3": 0.40546420952165296, "v4": 0.44689282677619474}


def _check_t(name, t, tol):
    if abs(t - T_EXPECT[name]) > tol:
        raise SystemExit(f"STOP: recomputed {name} cutoff {t} != recorded {T_EXPECT[name]}")


def _rec(U, score, wrong, answered, request, plain_wrong):
    return {"q": np.array(U["q"]), "item": np.array(U["item"]), "cond": np.array(U["cond"]), "score": np.asarray(score, float),
            "wrong": np.asarray(wrong, bool), "answered": np.asarray(answered, bool), "request": np.asarray(request, bool),
            "plain_wrong": np.asarray(plain_wrong, bool), "first_score": None}


def chosen_v2(U, t):
    sf0, sn0, snm, sfm = U["sf0"], U["sn0"], U["snm"], U["sfm"]
    fl = np.asarray(U["flag"], bool)
    s = np.where(sf0 <= t, sf0, np.where(fl, np.where(sn0 <= t, sn0, snm), sfm))
    w = np.where(sf0 <= t, U["wf0"], np.where(fl, np.where(sn0 <= t, U["wn0"], U["wnm"]), U["wfm"]))
    return s, w


def chosen_best(U):
    fl = np.asarray(U["flag"], bool)
    return np.where(fl, U["snm"], U["sfm"]), np.where(fl, U["wnm"], U["wfm"])


def extract22(out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    parts = {p: E.load_part(INNOV / "K21_outputs" / p) for p in E.PARTS}
    parts.update({p: E.load_part(INNOV / "K22_outputs" / p) for p in K22.CONF})
    k20_loaded = E.K20E.load(INNOV / "K20_outputs")
    stored = {r["key"]: r["lab"] for r in k20_loaded[0] if r["lab"] is not None}
    T, J = E.build(parts, stored)
    for p in parts.values():
        p["hid"].clear()
    W = T["wrong"]
    X5 = K22.agreement(T, J)
    is_tr = np.array([s in E.TRAIN_SPLITS for s in T["split"]]) & T["ok"] & T["labeled"]
    is_ev = ~np.array([s in E.TRAIN_SPLITS for s in T["split"]]) & T["ok"] & T["labeled"]
    tri, evi = np.where(is_tr)[0], np.where(is_ev)[0]
    fit2 = E.fit_s2(T["H"][tri], T["s1"][tri], W[tri], [T["group"][i] for i in tri])
    fit3 = K22.fit_s3(fit2, T["s1"][tri], X5[tri], W[tri], [T["group"][i] for i in tri])
    S2 = np.full(len(T["key"]), np.inf); S3 = np.full(len(T["key"]), np.inf)
    S2[tri], S3[tri] = fit2["oof"], fit3["oof"]
    S2[evi] = E.score_s2(fit2, T["H"][evi], T["s1"][evi])
    S3[evi] = K22.score_s3(fit2, fit3, T["H"][evi], T["s1"][evi], X5[evi])
    pc = E.fit_pc(J)
    tr_jobs = [k for k, r in J["jobs"].items() if r["split"] in E.TRAIN_SPLITS]
    ev_jobs = [k for k, r in J["jobs"].items() if r["split"] not in E.TRAIN_SPLITS]
    flag = {**E.flags_for(pc, J, tr_jobs, use_oof=True), **E.flags_for(pc, J, ev_jobs)}
    first_tr = [i for i in tri if T["ci"][i] == 0]
    t2, _ = E.certify(E.units(T, J, S2, W, flag, E.TRAIN_SPLITS), np.quantile(S2[first_tr], E.GRID_LEVELS), reanswer=True)
    t3, _ = K22.certify_safe(E.units(T, J, S3, W, flag, E.TRAIN_SPLITS), np.quantile(S3[first_tr], E.GRID_LEVELS))
    _check_t("v2", t2, 1e-9); _check_t("v3", t3, 1e-6)
    kf = E.k20_fit(INNOV / "K20_outputs", "lave", k20_loaded)
    _check_t("v1", kf["t"], 1e-4)
    recs = {}
    for setname, splits in (("TEST-B", ("partB",)), ("TEST-fresh", ("fresh2",)), ("CONFIRM", K22.CONF)):
        U2 = E.units(T, J, S2, W, flag, splits); U3 = E.units(T, J, S3, W, flag, splits)
        assert U2["fkey"] == U3["fkey"]
        pw = U3["wf0"].copy()
        # v1 (K20 refit on K21 features; reproduces K20 100% on TEST-B)
        (p1, w1, r1), aux = E.k20_on_k21(kf, T, J, U3)
        S, F = aux["S"], aux["flag"]
        sf0 = np.array([S.get(k, np.inf) for k in U3["fkey"]]); sn0 = np.array([S.get(k, np.inf) for k in U3["nkey"]])
        wf0 = U3["wf0"]; wn0 = U3["wn0"]
        fl1 = np.array([bool(F.get(k, False)) for k in U3["fkey"]])
        s1c = np.where(sf0 <= kf["t"], sf0, np.where(fl1, sn0, sf0)); w1c = np.where(sf0 <= kf["t"], wf0, np.where(fl1, wn0, wf0))
        if setname in ("TEST-B", "TEST-fresh"):
            rc = _rec(U3, s1c, w1c, p1 != "none", r1, pw); rc["first_score"] = sf0; rc["first_wrong"] = wf0
            assert np.array_equal(rc["answered"] & rc["wrong"], w1 & (p1 != "none")), "v1 chosen-answer wrong marks differ from policy"
            recs[f"v1|{setname}"] = rc
        # v2
        p2, w2, r2 = E.policy(U2, t2, True)
        s2c, w2c = chosen_v2(U2, t2)
        if setname in ("TEST-fresh", "CONFIRM"):
            rc = _rec(U2, s2c, w2c, p2 != "none", r2, pw); rc["first_score"] = U2["sf0"]; rc["first_wrong"] = U2["wf0"]
            assert np.array_equal(w2[p2 != "none"], w2c[p2 != "none"]), "v2 chosen-answer marks differ from policy"
            recs[f"v2|{setname}"] = rc
        # v3
        if setname == "CONFIRM":
            p3, w3, r3 = K22.safe(U3, t3)
            s3c, w3c = chosen_best(U3)
            rc = _rec(U3, s3c, w3c, p3 != "none", r3, pw); rc["first_score"] = U3["sf0"]; rc["first_wrong"] = U3["wf0"]
            assert np.array_equal(w3[p3 != "none"], w3c[p3 != "none"]), "v3 chosen-answer marks differ from policy"
            recs[f"v3|{setname}"] = rc
    save(out / "records22.npz", recs, {"t1": kf["t"], "t2": t2, "t3": t3})


def extract25(out_dir):
    import k25_eval as K25
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    parts = ("fresh4a", "fresh4b")
    P = {p: E.load_part(INNOV / "K21_outputs" / p) for p in ("train_k20set", "train_new")}
    P.update({p: E.load_part(INNOV / "K25_outputs" / p) for p in parts})
    rows = E.K20E.load(INNOV / "K20_outputs")[0]
    stored = {r["key"]: r["lab"] for r in rows if r["lab"] is not None}
    T, J = E.build(P, stored)
    for p in P.values():
        p["hid"].clear()
    dirs = [INNOV / "K24_checker" / f"K24_checker_{p}_outputs" for p in ("train_k20set", "train_new")] + \
           [INNOV / "K25_checker" / f"K25_checker_{p}_outputs" for p in parts]
    chk = K25.load_checker_dirs(dirs)
    rep, units = K25.evaluate(T, J, chk, parts, 10, "lave")
    _check_t("v3", rep["t3"], 1e-6); _check_t("v4", rep["t5"], 1e-6)
    U3, U5, sy = units["U3"], units["U5"], units["sy"]
    recs = {}
    for name, U, key in (("v3", U3, "v3"), ("v4", U5, "v4")):
        p, w, r = sy[key][:3]
        s, wc = chosen_best(U)
        assert np.array_equal(w[p != "none"], wc[p != "none"]), f"{name} chosen-answer marks differ from policy"
        rc = _rec(U, s, wc, p != "none", r, U["wf0"]); rc["first_score"] = U["sf0"]; rc["first_wrong"] = U["wf0"]
        recs[f"{name}|CONFIRM-4"] = rc
    save(out / "records25.npz", recs, {"t3": rep["t3"], "t5": rep["t5"]})


def save(path, recs, meta):
    flat = {}
    for k, r in recs.items():
        for f, v in r.items():
            flat[f"{k}|{f}"] = np.asarray(v)
    np.savez_compressed(path, **flat)
    Path(str(path).replace(".npz", "_meta.json")).write_text(json.dumps({"keys": list(recs), **meta}, indent=1))
    print("saved", path, list(recs))


def load_recs(out):
    recs = {}
    for f in ("records22.npz", "records25.npz"):
        z = np.load(Path(out) / f, allow_pickle=True)
        for k in z.files:
            v, s, fld = k.split("|", 2)
            recs.setdefault(f"{v}|{s}", {})[fld] = z[k]
    return recs


# ----------------------------------------------------------------------------- measures (ECE method of ece_eval.py)
def ece(p, y, bins=10, mass=False):
    p = np.asarray(p, float); y = np.asarray(y, float)
    if not len(p):
        return float("nan")
    if mass:
        edges = np.quantile(p, np.linspace(0, 1, bins + 1)); edges[0], edges[-1] = -np.inf, np.inf
    else:
        edges = np.linspace(0, 1, bins + 1); edges[0], edges[-1] = -np.inf, np.inf
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    e = 0.0
    for k in range(bins):
        m = b == k
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def reading(e):
    return "well calibrated" if e <= 0.05 else "moderately calibrated" if e <= 0.10 else "poorly calibrated"


def boot_ece(q, p, y, B=D.B):
    uq, inv = np.unique(q, return_inverse=True)
    groups = [np.where(inv == i)[0] for i in range(len(uq))]
    rng = np.random.default_rng(BOOT_SEED)
    vals = []
    for _ in range(B):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(uq), len(uq))])
        vals.append(ece(p[idx], y[idx]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def cal_block(q, p, y, B):
    p = np.clip(np.asarray(p, float), 0, 1); y = np.asarray(y, float)
    e = ece(p, y)
    return {"n": int(len(p)), "ece10": e, "ece10_ci95": boot_ece(np.asarray(q), p, y, B) if B else None, "reading": reading(e),
            "ece15": ece(p, y, 15), "ece10_mass": ece(p, y, 10, True), "brier": float(np.mean((p - y) ** 2)),
            "mean_pred_minus_obs": float(p.mean() - y.mean()), "mean_pred": float(p.mean()), "obs_wrong": float(y.mean())}


# ----------------------------------------------------------------------------- ambiguity
ART = re.compile(r"\b(a|an|the)\b")


def norm(a):
    a = (a or "").lower().strip()
    a = re.sub(r"[^\w\s]", " ", a)
    a = ART.sub(" ", a)
    return " ".join(a.split())


def agreement_map():
    files = [INNOV / "K21_outputs" / "test" / "items_refs.json"] + [INNOV / "K22_outputs" / p / "items_refs.json" for p in K22.CONF] + \
            [INNOV / "K25_outputs" / p / "items_refs.json" for p in ("fresh4a", "fresh4b")]
    ag = {}
    for f in files:
        for k, refs in json.loads(Path(f).read_text())["refs"].items():
            r = [norm(x) for x in refs]
            ag[k] = max(r.count(x) for x in set(r)) / len(r) if r else np.nan
    return ag


def per100(rc, m):
    a, w = rc["answered"][m], rc["wrong"][m]
    n = int(m.sum())
    right = 100 * float((a & ~w).sum() / n); wrong = 100 * float((a & w).sum() / n)
    na = int(a.sum()); k = int((a & w).sum())
    lo, hi = wilson(k, na)
    return {"n": n, "right": right, "wrong": wrong, "not_answered": 100 - right - wrong, "new_photos": 100 * float(rc["request"][m].mean()),
            "error_rate": 100 * k / na if na else None, "wilson95": [100 * lo, 100 * hi] if na else None,
            "plain_right": 100 * float((~rc["plain_wrong"][m]).mean()), "plain_wrong": 100 * float(rc["plain_wrong"][m].mean())}


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    ph = k / n; den = 1 + z * z / n; c = (ph + z * z / (2 * n)) / den; h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def amb_diff(rc, ma, mc, B=D.B):
    """not-answered per 100, ambiguous - clear-cut; bootstrap questions within each group."""
    rng = np.random.default_rng(BOOT_SEED)
    def groups(m):
        q = rc["q"][m]; uq, inv = np.unique(q, return_inverse=True)
        na = (~rc["answered"][m]).astype(float)
        return np.bincount(inv, na, len(uq)), np.bincount(inv, minlength=len(uq)).astype(float)
    sa, na_ = groups(ma); sc, nc = groups(mc)
    pt = 100 * (sa.sum() / na_.sum() - sc.sum() / nc.sum())
    v = []
    for _ in range(B):
        ia = rng.integers(0, len(sa), len(sa)); ic = rng.integers(0, len(sc), len(sc))
        v.append(100 * (sa[ia].sum() / na_[ia].sum() - sc[ic].sum() / nc[ic].sum()))
    lo, hi = float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
    return {"delta_not_answered_per100": float(pt), "ci95": [lo, hi],
            "reading": "stays silent more on ambiguous questions" if lo > 0 else "stays silent less" if hi < 0 else "no clear difference"}


def analyse(out_dir, B=D.B):
    out = Path(out_dir)
    recs = load_recs(out)
    ag = agreement_map()
    res = {"predeclaration_sha16": "3c284bff733462bc", "calibration": {}, "ambiguity": {}}
    for key, rc in recs.items():
        q = rc["q"]; cond = rc["cond"]
        C = {"primary_answer_it_would_give": cal_block(q, rc["score"], rc["wrong"], B)}
        a = rc["answered"]
        C["answers_actually_given"] = cal_block(q[a], rc["score"][a], rc["wrong"][a], B)
        fs = np.asarray(rc["first_score"], float); ok = np.isfinite(fs)
        C["first_answers_first_photo"] = cal_block(q[ok], fs[ok], rc["first_wrong"][ok], 0)
        C["per_type"] = {c: cal_block(q[cond == c], rc["score"][cond == c], rc["wrong"][cond == c], 0) for c in FIRST}
        res["calibration"][key] = C
        A = np.array([ag.get(x, np.nan) for x in q])
        if np.isnan(A).any():
            raise SystemExit(f"STOP: {int(np.isnan(A).sum())} units of {key} have no human answers")
        ma, mc = A <= 0.5, A >= 0.8
        R = {"share_ambiguous_questions": float(np.mean([ag[x] <= 0.5 for x in set(q)])),
             "ambiguous": per100(rc, ma), "clear_cut": per100(rc, mc),
             "sensitivity": {"le_0.4": per100(rc, A <= 0.4), "le_0.6": per100(rc, A <= 0.6)}}
        e = R["ambiguous"]["error_rate"]
        R["AMB-1"] = {"error_rate_ambiguous": e, "wilson95": R["ambiguous"]["wilson95"],
                      "reading": "the limit holds on ambiguous questions" if e is not None and e <= 20 else "the limit does not hold on ambiguous questions"}
        R["AMB-2"] = amb_diff(rc, ma, mc, B)
        R["AMB-3"] = {"right_minus_plain": R["ambiguous"]["right"] - R["ambiguous"]["plain_right"],
                      "wrong_minus_plain": R["ambiguous"]["wrong"] - R["ambiguous"]["plain_wrong"]}
        res["ambiguity"][key] = R
    (out / "CAL_AMB_report.json").write_text(json.dumps(res, indent=1))
    figures(out, recs)
    (out / "CAL_AMB_report.md").write_text(report_md(res))
    print((out / "CAL_AMB_report.md").read_text())


def figures(out, recs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = list(recs)
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.6), dpi=150)
    for ax, key in zip(axes.flat, keys):
        rc = recs[key]; p = np.clip(rc["score"].astype(float), 0, 1); y = rc["wrong"].astype(float)
        edges = np.linspace(0, 1, 11); b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, 9)
        xs, ys, ns = [], [], []
        for k in range(10):
            m = b == k
            if m.sum() >= 5:
                xs.append(p[m].mean()); ys.append(y[m].mean()); ns.append(m.sum())
        ax.plot([0, 1], [0, 1], color="#999", lw=1, ls="--")
        ax.plot(xs, ys, "o-", color="#2a78d6", lw=1.6, ms=4)
        ax.set_title(f"{key.replace('|', ' on ')}\nECE {ece(p, y):.3f}", fontsize=10)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.tick_params(labelsize=8)
        ax.set_xlabel("predicted chance of being wrong", fontsize=8); ax.set_ylabel("actually wrong", fontsize=8)
    for ax in list(axes.flat)[len(keys):]:
        ax.axis("off")
    fig.tight_layout(); fig.savefig(out / "CAL_reliability.png"); plt.close(fig)


def report_md(r):
    L = ["# Calibration and ambiguity of DAU-VLM v1–v4", "",
         "Read by `docs/CAL_AMB_V1-V4_PREDECLARATION.md` (sha 3c284bff…). All numbers *(measured)*; LAVE label; each version on its own never-used set(s).", "",
         "## Part 1: calibration of the score that drives each decision", "",
         "Primary population: the answer each version would give for each first photo (answered or not). 10 equal-width bins; bootstrap over questions B = 10,000.", "",
         "| Version / set | n | ECE (10 bins) [95% CI] | Reading | ECE 15 bins | ECE equal-mass | Brier | mean predicted − observed |",
         "|---|---|---|---|---|---|---|---|"]
    for k, C in r["calibration"].items():
        c = C["primary_answer_it_would_give"]
        L.append(f"| {k.replace('|', ' / ')} | {c['n']} | {c['ece10']:.3f} [{c['ece10_ci95'][0]:.3f}, {c['ece10_ci95'][1]:.3f}] | {c['reading']} | "
                 f"{c['ece15']:.3f} | {c['ece10_mass']:.3f} | {c['brier']:.3f} | {c['mean_pred_minus_obs']:+.3f} |")
    L += ["", "Answers actually given (score ≤ cutoff) and first answers:", "",
          "| Version / set | given: n | given: ECE | given: predicted vs observed wrong | first answers: ECE | first: predicted − observed |", "|---|---|---|---|---|---|"]
    for k, C in r["calibration"].items():
        g, f = C["answers_actually_given"], C["first_answers_first_photo"]
        L.append(f"| {k.replace('|', ' / ')} | {g['n']} | {g['ece10']:.3f} | {100 * g['mean_pred']:.1f}% vs {100 * g['obs_wrong']:.1f}% | {f['ece10']:.3f} | {f['mean_pred_minus_obs']:+.3f} |")
    L += ["", "Per photo type (primary population; ECE / mean predicted − observed):", "", "| Version / set | clear | blurred | covered | dark |", "|---|---|---|---|---|"]
    for k, C in r["calibration"].items():
        L.append(f"| {k.replace('|', ' / ')} | " + " | ".join(f"{C['per_type'][c]['ece10']:.3f} / {C['per_type'][c]['mean_pred_minus_obs']:+.3f}" for c in FIRST) + " |")
    L += ["", "![Reliability](CAL_reliability.png)", "", "## Part 2: ambiguous questions (≤ 5 of 10 people gave the same answer) vs clear-cut (≥ 8 of 10)", "",
          "| Version / set | ambiguous share | group | right | wrong | not answered | new photos | wrong among answered [Wilson] | plain right / wrong |", "|---|---|---|---|---|---|---|---|---|"]
    for k, R in r["ambiguity"].items():
        for g in ("ambiguous", "clear_cut"):
            x = R[g]
            L.append(f"| {k.replace('|', ' / ')} | {100 * R['share_ambiguous_questions']:.1f}% | {g.replace('_', '-')} (n {x['n']}) | {x['right']:.1f} | {x['wrong']:.1f} | "
                     f"{x['not_answered']:.1f} | {x['new_photos']:.1f} | {x['error_rate']:.1f}% [{x['wilson95'][0]:.1f}, {x['wilson95'][1]:.1f}] | "
                     f"{x['plain_right']:.1f} / {x['plain_wrong']:.1f} |")
    L += ["", "| Version / set | AMB-1 (limit on ambiguous) | AMB-2 not answered, ambiguous − clear-cut [95% CI] | AMB-3 right / wrong vs plain (ambiguous) | sensitivity ≤0.4 / ≤0.6 error |", "|---|---|---|---|---|"]
    for k, R in r["ambiguity"].items():
        a1, a2, a3, s = R["AMB-1"], R["AMB-2"], R["AMB-3"], R["sensitivity"]
        L.append(f"| {k.replace('|', ' / ')} | {a1['error_rate_ambiguous']:.1f}%: {a1['reading']} | {a2['delta_not_answered_per100']:+.1f} "
                 f"[{a2['ci95'][0]:+.1f}, {a2['ci95'][1]:+.1f}]: {a2['reading']} | {a3['right_minus_plain']:+.1f} / {a3['wrong_minus_plain']:+.1f} | "
                 f"{s['le_0.4']['error_rate']:.1f}% / {s['le_0.6']['error_rate']:.1f}% |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    cmd, out = sys.argv[1], sys.argv[2]
    {"extract22": extract22, "extract25": extract25, "analyse": analyse}[cmd](out)
