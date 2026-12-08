"""K22: DAU-VLM v3 (retake every damaged photo, keep the best answer; safe and answer-everything modes), read by
docs/K22_DAUVLM_V3_PREDECLARATION.md.

  python code/k22_eval.py <out_dir> <K21_outputs_root> <K22_outputs_root> [--b 10000]

<K21_outputs_root>: train_k20set/, train_new/, test/ (K21). <K22_outputs_root>: fresh3a/, fresh3b/ (K22 notebooks).
TRAIN = K21's TRAIN; CONFIRM = fresh3a + fresh3b (545 questions x 4 first photos). TEST-B / TEST-fresh = secondary.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binom
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k21_eval as E  # noqa: E402

D, K, E19 = E.D, E.K, E.E19
CONF = ("fresh3a", "fresh3b")
SECONDARY = {"TEST-B": ("partB",), "TEST-fresh": ("fresh2",)}
K21_T = 0.3264353187415663            # K21's certified v2 cutoff (K21_report.json "t")
EXPECTED_CONF = 545 * 7
N_EXTRA = 5


# ----------------------------------------------------------------------------- agreement features (no model call)
def _norm(a):
    a = re.sub(r"[^a-z0-9 ]", " ", (a or "").lower()); a = re.sub(r"\b(a|an|the)\b", " ", a)
    return " ".join(a.split())


def agreement(T, J):
    """Per candidate: vote share among the question-version's answers (first + samples), number of distinct
    candidates, is-first, s1_tf minus the best s1_tf of that photo's candidates, answer length in words."""
    n = len(T["key"])
    X = np.zeros((n, N_EXTRA))
    for k, idx in J["cands"].items():
        j = J["jobs"].get(k, {})
        ans = [a for a in [_norm(j.get("a0"))] + [_norm(s) for s in j.get("samples", [])] if a]
        s1s = T["s1"][idx]
        top = np.nanmax(s1s) if np.isfinite(s1s).any() else np.nan
        for i in idx:
            c = _norm(T["text"][i])
            X[i] = [sum(a == c for a in ans) / max(len(ans), 1), len(idx), float(T["ci"][i] == 0),
                    (T["s1"][i] - top) if np.isfinite(T["s1"][i]) and np.isfinite(top) else 0.0, len(T["text"][i].split())]
    return X


# ----------------------------------------------------------------------------- S3 = S2's probes + stacker with agreement
def fit_s3(fit2, s1, extra, y, groups, seed=E.SEED):
    y = np.asarray(y, int)
    folds = E._folds(y, groups, seed)
    Xs = np.column_stack([fit2["oof_layers"], E19.impute(s1, s1), extra])
    oof = np.zeros(len(y))
    for a, b in folds:
        oof[b] = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(Xs[a], y[a]).predict_proba(Xs[b])[:, 1]
    stack = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(Xs, y)
    return {"stack": stack, "s1_ref": np.asarray(s1, float), "oof": oof, "oof_auroc": E19.auc(oof, y.astype(bool))}


def score_s3(fit2, fit3, H, s1, extra):
    L = np.column_stack([E._dec(fit2["probes"][li], H[:, li, :]) for li in range(H.shape[1])])
    return fit3["stack"].predict_proba(np.column_stack([L, E19.impute(s1, fit3["s1_ref"]), extra]))[:, 1]


# ----------------------------------------------------------------------------- v3 decisions
def safe(U, t):
    """Flagged: retake, answer the retake's lowest-S3 candidate if <= t. Else: the first photo's lowest-S3 candidate."""
    fl = np.asarray(U["flag"], bool)
    s = np.where(fl, U["snm"], U["sfm"]); w = np.where(fl, U["wnm"], U["wfm"])
    ans = s <= t
    path = np.where(ans, np.where(fl, "new", "first"), "none").astype(object)
    return path, w & ans, fl.copy()


def answer_all(U):
    return safe(U, np.inf)


def plain(U):
    n = len(U["sf0"])
    return np.full(n, "first", dtype=object), np.asarray(U["wf0"], bool).copy(), np.zeros(n, bool)


def certify_safe(U, grid, alpha=E.ALPHA, delta=E.DELTA):
    chosen, trace = -np.inf, []
    for lam in np.sort(np.asarray(grid, float)):
        p, w, _ = safe(U, lam); a = p != "none"; n, k = int(a.sum()), int((w & a).sum())
        pv = float(binom.cdf(k, n, alpha)) if n else 0.0
        trace.append({"lam": float(lam), "answered": n, "wrong": k, "p": pv})
        if n and pv > delta:
            break
        chosen = float(lam)
    return chosen, trace


def tests(q, v3s, v3a, v2, pl, b):
    bidx = D._boot_idx(len(set(q)), b)
    right = lambda x: 100 * ((x[0] != "none") & ~x[1])  # noqa: E731
    wrong = lambda x: 100 * ((x[0] != "none") & x[1])  # noqa: E731
    R = {"K22-H1": E.paired(q, right(v3s), right(v2), bidx), "K22-H2": E.error_test(v3s[0], v3s[1]),
         "K22-H3": E.paired(q, right(v3a), right(pl), bidx), "K22-H4": E.paired(q, wrong(pl), wrong(v3a), bidx),
         "safe_minus_plain_right": E.paired(q, right(v3s), right(pl), bidx),
         "safe_minus_plain_wrong": E.paired(q, wrong(v3s), wrong(pl), bidx)}
    R["holm"] = K.holm({h: R[h]["p_one_sided"] for h in ("K22-H1", "K22-H3", "K22-H4")})
    for h in ("K22-H1", "K22-H3", "K22-H4"):
        R[h]["final"] = ("supported" if R[h]["verdict"] == "supported" and R["holm"][h]
                         else "supported by the CI, not after Holm" if R[h]["verdict"] == "supported" else R[h]["verdict"])
    R["adoption"] = {"adopt_v3": bool(R["K22-H1"]["final"] == "supported" and R["K22-H2"]["verdict"] != "broken"),
                     "answer_all_beats_plain": bool(R["K22-H3"]["final"] == "supported" and R["K22-H4"]["final"] == "supported"),
                     "rule": "v3 replaces v2 if K22-H1 supported after Holm and K22-H2 not broken; the answer-everything claim needs H3 and H4"}
    return R


def readings(U, systems):
    cond = np.array(U["cond"])
    out = {"per_condition": {}, "pooled": {name: E.per100(*x) for name, x in systems.items()}}
    for c in E.FIRST:
        m = cond == c
        out["per_condition"][c] = {name: E.per100(*(a[m] for a in x)) for name, x in systems.items()}
        out["per_condition"][c]["ceiling_first_photo"] = 100 * float(np.asarray(U["ceil_f"])[m].mean())
        out["per_condition"][c]["ceiling_first_or_new"] = 100 * float(np.asarray(U["ceil_fn"])[m].mean())
    out["pooled"]["ceiling_first_photo"] = 100 * float(np.mean(U["ceil_f"]))
    out["pooled"]["ceiling_first_or_new"] = 100 * float(np.mean(U["ceil_fn"]))
    return out


def stops(T, J, expected=EXPECTED_CONF, min_train=E.MIN_TRAIN):
    conf = [r for r in J["jobs"].values() if r["split"] in CONF]
    if len(conf) < expected:
        return f"CONFIRM incomplete: {len(conf)} of {expected} question-versions: resume"
    bad = [T["ckey"][i] for i in range(len(T["key"])) if T["split"][i] in CONF
           and (not T["has_h"][i] or (T["finite"][i] and not T["labeled"][i]))]
    if bad:
        return f"{len(bad)} CONFIRM candidates lack features or a label (e.g. {bad[:3]}): resume"
    ntr = sum(1 for r in J["jobs"].values() if r["split"] in E.TRAIN_SPLITS and "failed" not in r)
    if ntr < min_train:
        return f"only {ntr} TRAIN question-versions"
    return None


def evaluate(T, J, b=D.B, label="lave", expected=EXPECTED_CONF, min_train=E.MIN_TRAIN, k21_t=K21_T, check_t=True):
    st = stops(T, J, expected, min_train)
    if st:
        return {"stop": st}
    W = T["wrong"] if label == "lave" else T["wrong_vqa"]
    X5 = agreement(T, J)
    is_tr = np.array([s in E.TRAIN_SPLITS for s in T["split"]]) & T["ok"] & T["labeled"]
    is_ev = ~np.array([s in E.TRAIN_SPLITS for s in T["split"]]) & T["ok"] & T["labeled"]
    tri, evi = np.where(is_tr)[0], np.where(is_ev)[0]
    fit2 = E.fit_s2(T["H"][tri], T["s1"][tri], W[tri], [T["group"][i] for i in tri])
    fit3 = fit_s3(fit2, T["s1"][tri], X5[tri], W[tri], [T["group"][i] for i in tri])
    S2 = np.full(len(T["key"]), np.inf); S3 = np.full(len(T["key"]), np.inf)
    S2[tri], S3[tri] = fit2["oof"], fit3["oof"]
    if len(evi):
        S2[evi] = E.score_s2(fit2, T["H"][evi], T["s1"][evi])
        S3[evi] = score_s3(fit2, fit3, T["H"][evi], T["s1"][evi], X5[evi])
    pc = E.fit_pc(J)
    tr_jobs = [k for k, r in J["jobs"].items() if r["split"] in E.TRAIN_SPLITS]
    ev_jobs = [k for k, r in J["jobs"].items() if r["split"] not in E.TRAIN_SPLITS]
    flag = {**E.flags_for(pc, J, tr_jobs, use_oof=True), **E.flags_for(pc, J, ev_jobs)}
    first_tr = [i for i in tri if T["ci"][i] == 0]
    # v2 (frozen recipe) cutoff, recomputed
    U2 = E.units(T, J, S2, W, flag, E.TRAIN_SPLITS)
    t2, _ = E.certify(U2, np.quantile(S2[first_tr], E.GRID_LEVELS), reanswer=True)
    if check_t and label == "lave" and abs(t2 - k21_t) > 1e-9:
        return {"stop": f"recomputed v2 cutoff {t2} != K21's {k21_t}"}
    # v3 cutoff on the safe policy
    U3 = E.units(T, J, S3, W, flag, E.TRAIN_SPLITS)
    t3, trace = certify_safe(U3, np.quantile(S3[first_tr], E.GRID_LEVELS))
    rep = {"label": label, "t_v2": t2, "t_v3": t3, "ltt_trace_v3": trace[-3:],
           "train_oof_auroc_S2": fit2["oof_auroc"], "train_oof_auroc_S3": fit3["oof_auroc"],
           "train_oof_auroc_S3_first": E19.auc(S3[first_tr], W[first_tr]), "train_oof_auroc_S2_first": E19.auc(S2[first_tr], W[first_tr]),
           "photo_check_auroc": pc["oof_auroc"], "train": readings(U3, {"v3_safe": safe(U3, t3), "v3_all": answer_all(U3), "plain": plain(U3)})}
    out_units = {}
    for name, splits in (("CONFIRM", CONF),) + tuple(SECONDARY.items()):
        if not any(r["split"] in splits for r in J["jobs"].values()):
            continue
        Uv3 = E.units(T, J, S3, W, flag, splits); Uv2 = E.units(T, J, S2, W, flag, splits)
        assert Uv3["fkey"] == Uv2["fkey"]
        sy = {"plain": plain(Uv3), "v2": E.policy(Uv2, t2, True), "v3_safe": safe(Uv3, t3), "v3_all": answer_all(Uv3)}
        R = {"questions": len(set(Uv3["q"])), "units": len(Uv3["sf0"]), **readings(Uv3, sy),
             "tests": tests(Uv3["q"], sy["v3_safe"], sy["v3_all"], sy["v2"], sy["plain"], b),
             "two_plus": float(np.mean([r.get("n_cands", 0) >= 2 for r in J["jobs"].values() if r["split"] in splits])),
             "failed_first_photos": int(np.sum(Uv3["fail_f"]))}
        ei = [i for i in evi if T["split"][i] in splits]; f0 = [i for i in ei if T["ci"][i] == 0]
        R["auroc_S3_first"] = E19.auc(S3[f0], W[f0]); R["auroc_S3_all"] = E19.auc(S3[ei], W[ei])
        R["auroc_S2_first"] = E19.auc(S2[f0], W[f0])
        R["seen_before"] = name != "CONFIRM"
        rep[name] = R
        out_units[name] = (Uv3, sy)
    rep["_units"] = out_units
    return rep


def times(U, sy, metas):
    def med(k):
        v = [m[k] for m in metas if m.get(k) is not None]
        return float(np.median(v)) if v else None
    g, c, s = med("sec_gen"), med("sec_check"), med("sec_samples")
    if None in (g, c, s):
        return None
    fl = np.asarray(U["flag"], bool); ncf = np.asarray(U["ncf"], float); ncn = np.asarray(U["ncn"], float)
    v3 = np.where(fl, g + c + g + s + c * ncn, g + c + s + c * np.maximum(ncf - 1, 0))
    return {"median_sec_gen": g, "median_sec_check": c, "median_sec_samples": s, "v3_mean_sec_per_photo": float(v3.mean()),
            "note": "composed from per-pass medians: first answer + its check (photo check); flagged: a retake with its "
                    "answer, 5 samples and one check per candidate; else 5 samples and a check per extra candidate"}


def strip(r):
    return {k: v for k, v in r.items() if not k.startswith("_")}


def write_cases(out_dir, rep):
    with open(Path(out_dir) / "K22_cases.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["set", "item", "condition", "flag", "S3_best_first", "wrong_best_first", "S3_best_retake", "wrong_best_retake",
                    "wrong_first_answer", "v3_safe_path", "v3_safe_wrong", "v3_all_wrong", "v2_path", "v2_wrong"])
        for name, (U, sy) in rep["_units"].items():
            for n in range(len(U["sf0"])):
                w.writerow([name, int(U["item"][n]), U["cond"][n], int(U["flag"][n]), f"{U['sfm'][n]:.4f}", int(U["wfm"][n]),
                            f"{U['snm'][n]:.4f}", int(U["wnm"][n]), int(U["wf0"][n]), sy["v3_safe"][0][n], int(sy["v3_safe"][1][n]),
                            int(sy["v3_all"][1][n]), sy["v2"][0][n], int(sy["v2"][1][n])])


def _f(x, d=1):
    return "–" if x is None else f"{x:.{d}f}"


def report_md(r):
    L = ["# K22 report: DAU-VLM v3 (retake damaged photos, keep the best answer)", "",
         "Read by `docs/K22_DAUVLM_V3_PREDECLARATION.md`. All numbers *(measured)*. Per 100 = per 100 first photos.", "",
         f"TRAIN: S2 AUROC {_f(r['train_oof_auroc_S2'], 3)} → S3 {_f(r['train_oof_auroc_S3'], 3)} (first answers "
         f"{_f(r['train_oof_auroc_S2_first'], 3)} → {_f(r['train_oof_auroc_S3_first'], 3)}); v2 cutoff {_f(r['t_v2'], 4)} (K21: 0.3264); "
         f"v3 cutoff {_f(r['t_v3'], 4)}.", ""]
    for name in ("CONFIRM", "TEST-B", "TEST-fresh"):
        R = r.get(name)
        if not R:
            continue
        L += [f"## {name}{' (seen before; descriptive)' if R['seen_before'] else ' (never used before)'}: {R['questions']} questions × 4 = {R['units']} first photos", "",
              "| Condition | System | Right | first photo / retake / re-answer | Wrong | Not answered | New photos | Error rate |",
              "|---|---|---|---|---|---|---|---|"]
        for c in E.FIRST + ["pooled"]:
            P = R["per_condition"][c] if c != "pooled" else R["pooled"]
            for s, lab in (("plain", "Plain Qwen"), ("v2", "DAU-VLM v2"), ("v3_safe", "v3 safe"), ("v3_all", "v3 answer-all")):
                d = P[s]
                L.append(f"| {c} | {lab} | {_f(d['right'])} | {_f(d['right_first'])} / {_f(d['right_new'])} / {_f(d['right_re'] + d['right_new_re'])} | "
                         f"{_f(d['wrong'])} | {_f(d['none'])} | {_f(d['requests'])} | {_f(d['error_rate'])}% |")
        T = R["tests"]
        L += ["", f"Ceiling: first photo {_f(R['pooled']['ceiling_first_photo'])}, first or retake {_f(R['pooled']['ceiling_first_or_new'])}. "
              f"S3 AUROC first answers {_f(R['auroc_S3_first'], 3)} (S2 {_f(R['auroc_S2_first'], 3)}), all candidates {_f(R['auroc_S3_all'], 3)}.", "",
              "| Test | Difference per 100 | 95% CI | one-sided p | Reading |", "|---|---|---|---|---|"]
        for h, lab in (("K22-H1", "right, v3 safe − v2"), ("K22-H3", "right, v3 answer-all − plain"), ("K22-H4", "wrong, plain − v3 answer-all"),
                       ("safe_minus_plain_right", "right, v3 safe − plain (descriptive)"), ("safe_minus_plain_wrong", "wrong, v3 safe − plain (descriptive)")):
            x = T[h]
            L.append(f"| {h if h.startswith('K22') else '–'} {lab} | {_f(x['delta_per100'], 2)} | [{_f(x['ci95'][0], 2)}, {_f(x['ci95'][1], 2)}] | "
                     f"{x['p_one_sided']:.4f} | {x.get('final', x['verdict'])} |")
        e = T["K22-H2"]
        L += ["", f"K22-H2: v3 safe error {_f(e['error_rate'])}% ({e['wrong']}/{e['answered']}), Wilson [{_f(e['wilson95'][0])}, {_f(e['wilson95'][1])}] → **{e['verdict']}**.", ""]
        if name == "CONFIRM":
            a = T["adoption"]
            L += [f"**Adoption:** {'v3 replaces v2' if a['adopt_v3'] else 'v2 stays; v3 is a tested extension'}. "
                  f"**Answer-everything claim:** {'supported' if a['answer_all_beats_plain'] else 'not supported'}.", ""]
    if "times" in r and r["times"]:
        tm = r["times"]
        L += [f"Time *(composed from measured medians)*: v3 about {_f(tm['v3_mean_sec_per_photo'])} s per first photo.", ""]
    return "\n".join(L)


def run_all(out_dir, k21_root, k22_root, b=D.B, expected=EXPECTED_CONF, min_train=E.MIN_TRAIN):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    parts = {p: E.load_part(Path(k21_root) / p) for p in E.PARTS}
    parts.update({p: E.load_part(Path(k22_root) / p) for p in CONF})
    rows = E.K20E.load(E.INNOV / "K20_outputs")[0]
    stored = {r["key"]: r["lab"] for r in rows if r["lab"] is not None}
    T, J = E.build(parts, stored)
    for p in parts.values():
        p["hid"].clear()
    rep = evaluate(T, J, b, "lave", expected, min_train)
    if "stop" in rep:
        (out_dir / "K22_report.json").write_text(json.dumps(rep, indent=1)); print(rep["stop"]); return rep
    rep["times"] = times(rep["_units"]["CONFIRM"][0], rep["_units"]["CONFIRM"][1], [parts[p]["meta"] for p in CONF])
    rep["run_facts"] = {p: parts[p]["meta"] for p in CONF}
    write_cases(out_dir, rep)
    vq = evaluate(T, J, b, "vqa", expected, min_train, check_t=False)
    rep["vqa_label"] = strip(vq)
    (out_dir / "K22_report.json").write_text(json.dumps(strip(rep), indent=1, default=float))
    (out_dir / "K22_report.md").write_text(report_md(strip(rep)))
    print((out_dir / "K22_report.md").read_text())
    return rep


if __name__ == "__main__":
    a = sys.argv[1:]
    bb = int(a[a.index("--b") + 1]) if "--b" in a else D.B
    run_all(a[0], a[1], a[2], bb)
