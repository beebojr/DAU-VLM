"""K25: DAU-VLM v4 (v3 + Idefics3 checker) on CONFIRM-4, read by docs/K25_DAUVLM_V4_PREDECLARATION.md.

  python code/k25_eval.py <out_dir> <K25_qwen_root> <K24_checker_root> <K25_checker_root> [--b 10000] [--parts fresh4a,fresh4b]

<K25_qwen_root>:    fresh4a/, fresh4b/ (K25 Qwen notebook outputs: jobs, cands, judge, items_refs, feat_*.npz, k21_meta)
<K24_checker_root>: K24_checker_train_k20set_outputs/, K24_checker_train_new_outputs/ (TRAIN checker outputs)
<K25_checker_root>: K25_checker_<part>_outputs/ for each eval part (checker.jsonl, own.jsonl, chk_*.npz, judge_own.jsonl)
--parts lets the plumbing test run on other (already-seen) parts; the confirmation uses fresh4a,fresh4b only.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.simplefilter("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import decision_policy as D  # noqa: E402
import k14_eval as K  # noqa: E402
import k21_eval as E  # noqa: E402
import k22_eval as K22  # noqa: E402
import v4_trackc_eval as C  # noqa: E402

E19 = E.E19
T3_EXPECTED = 0.40546420952165296
T5_EXPECTED = 0.44689282677619474
TOL = 1e-6
FIRST = ["clean", "blur", "occlude", "lowlight"]


def load_checker_dirs(dirs):
    rows, own, hchk, judge = {}, {}, {}, {}
    for d in dirs:
        d = Path(d)
        for l in open(d / "checker.jsonl"):
            if l.strip():
                r = json.loads(l); rows[r["ckey"]] = r
        for l in open(d / "own.jsonl"):
            if l.strip():
                r = json.loads(l); own[r["key"]] = r
        for s in sorted(d.glob("chk_*.npz")):
            with np.load(s) as z:
                zc, zh = z["ckeys"].tolist(), z["hchk"]
            for k, ck in enumerate(zc):
                hchk[ck] = zh[k]
        if (d / "judge_own.jsonl").exists():
            for l in open(d / "judge_own.jsonl"):
                if l.strip():
                    r = json.loads(l); judge[r["key"]] = r
    return rows, own, hchk, judge


def stack_fit(Xtr, y, groups):
    y = np.asarray(y, int)
    oof = np.zeros(len(y))
    for a, b in E._folds(y, groups):
        oof[b] = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(Xtr[a], y[a]).predict_proba(Xtr[b])[:, 1]
    return oof, make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(Xtr, y)


def evaluate(T, J, chk, eval_splits, b, label="lave"):
    rows, own, hchk, judge = chk
    W = T["wrong"] if label == "lave" else T["wrong_vqa"]
    is_tr = np.array([s in E.TRAIN_SPLITS for s in T["split"]]) & T["ok"] & T["labeled"]
    is_ev = np.array([s in eval_splits for s in T["split"]]) & T["ok"] & T["labeled"]
    tri, evi = np.where(is_tr)[0], np.where(is_ev)[0]
    g_tr = [T["group"][i] for i in tri]
    # ---- S3 exactly as k22_eval
    X5 = K22.agreement(T, J)
    fit2 = E.fit_s2(T["H"][tri], T["s1"][tri], W[tri], g_tr)
    fit3 = K22.fit_s3(fit2, T["s1"][tri], X5[tri], W[tri], g_tr)
    S3 = np.full(len(W), np.inf); S3[tri] = fit3["oof"]; S3[evi] = K22.score_s3(fit2, fit3, T["H"][evi], T["s1"][evi], X5[evi])
    L2ev = np.column_stack([E._dec(fit2["probes"][li], T["H"][evi][:, li, :]) for li in range(T["H"].shape[1])])
    # ---- checker features
    get = lambda f: np.array([rows.get(ck, {}).get(f, np.nan) for ck in T["ckey"]], float)  # noqa: E731
    xv, xs1 = get("xv"), get("xs1")
    xv = E19.impute(xv, xv[tri]); xs1 = E19.impute(xs1, xs1[tri])
    xag = np.array([float(bool(own.get(k, {}).get("own")) and K22._norm(own[k]["own"]) == K22._norm(t)) for k, t in zip(T["key"], T["text"])])
    dim = next(iter(hchk.values())).shape
    Hc_tr = np.stack([hchk.get(T["ckey"][i], np.zeros(dim, np.float16)) for i in tri])
    fitc = E.fit_s2(Hc_tr, T["s1"][tri], W[tri], g_tr); del Hc_tr
    Hc_ev = np.stack([hchk.get(T["ckey"][i], np.zeros(dim, np.float16)) for i in evi])
    Lc_ev = np.column_stack([E._dec(fitc["probes"][li], Hc_ev[:, li, :]) for li in range(dim[0])]); del Hc_ev
    s1r = np.asarray(T["s1"][tri], float)
    Xtr = np.column_stack([fit2["oof_layers"], E19.impute(T["s1"][tri], s1r), X5[tri], xv[tri], xs1[tri], xag[tri], fitc["oof_layers"]])
    Xev = np.column_stack([L2ev, E19.impute(T["s1"][evi], s1r), X5[evi], xv[evi], xs1[evi], xag[evi], Lc_ev])
    oof5, stack5 = stack_fit(Xtr, W[tri], g_tr)
    S5 = np.full(len(W), np.inf); S5[tri] = oof5; S5[evi] = stack5.predict_proba(Xev)[:, 1]
    # ---- photo check and cutoffs
    pc = E.fit_pc(J)
    tr_jobs = [k for k, r in J["jobs"].items() if r["split"] in E.TRAIN_SPLITS]
    ev_jobs = [k for k, r in J["jobs"].items() if r["split"] in eval_splits]
    flag = {**E.flags_for(pc, J, tr_jobs, use_oof=True), **E.flags_for(pc, J, ev_jobs)}
    first_tr = [i for i in tri if T["ci"][i] == 0]
    t3, _ = K22.certify_safe(E.units(T, J, S3, W, flag, E.TRAIN_SPLITS), np.quantile(S3[first_tr], E.GRID_LEVELS))
    t5, tr5 = K22.certify_safe(E.units(T, J, S5, W, flag, E.TRAIN_SPLITS), np.quantile(S5[first_tr], E.GRID_LEVELS))
    rep = {"label": label, "t3": t3, "t5": t5, "ltt_trace_v4": tr5[-3:]}
    if label == "lave" and (abs(t3 - T3_EXPECTED) > TOL or abs(t5 - T5_EXPECTED) > TOL):
        rep["stop"] = f"recomputed cutoffs t3 {t3} / t5 {t5} differ from the pre-declared {T3_EXPECTED} / {T5_EXPECTED}"
        return rep, None
    U3 = E.units(T, J, S3, W, flag, eval_splits); U5 = E.units(T, J, S5, W, flag, eval_splits)
    assert U3["fkey"] == U5["fkey"]
    sy = {"plain": K22.plain(U3), "v3": K22.safe(U3, t3), "v3_all": K22.answer_all(U3), "v4": K22.safe(U5, t5), "v4_all": K22.answer_all(U5)}
    q = U5["q"]; bidx = D._boot_idx(len(set(q)), b)
    right = lambda x: 100 * ((x[0] != "none") & ~x[1])  # noqa: E731
    wrong = lambda x: 100 * ((x[0] != "none") & x[1])  # noqa: E731
    tests = {"K25-H1": E.paired(q, right(sy["v4"]), right(sy["v3"]), bidx), "K25-H2": E.error_test(sy["v4"][0], sy["v4"][1]),
             "K25-H3": E.paired(q, right(sy["v4_all"]), right(sy["plain"]), bidx), "K25-H4": E.paired(q, wrong(sy["plain"]), wrong(sy["v4_all"]), bidx),
             "v4_minus_plain_right": E.paired(q, right(sy["v4"]), right(sy["plain"]), bidx),
             "v4_minus_v3_wrong": E.paired(q, wrong(sy["v4"]), wrong(sy["v3"]), bidx)}
    tests["holm"] = K.holm({h: tests[h]["p_one_sided"] for h in ("K25-H1", "K25-H3", "K25-H4")})
    for h in ("K25-H1", "K25-H3", "K25-H4"):
        tests[h]["final"] = ("supported" if tests[h]["verdict"] == "supported" and tests["holm"][h] else
                             "supported by the CI, not after Holm" if tests[h]["verdict"] == "supported" else tests[h]["verdict"])
    cond = np.array(U5["cond"])
    per = {}
    for c in FIRST:
        m = cond == c
        per[c] = {n: E.per100(*(a[m] for a in x)) for n, x in sy.items()}
        for n in ("v3", "v4", "plain"):
            p = sy[n]; ans = (p[0] != "none") & m
            k_, n_ = int((p[1] & ans).sum()), int(ans.sum())
            w = E19.QL.wilson(k_, n_) if n_ else (np.nan, np.nan)
            per[c][n]["wilson95"] = [100 * w[0], 100 * w[1]]
        per[c]["ceiling_first_or_new"] = 100 * float(np.asarray(U5["ceil_fn"])[m].mean())
    pooled = {n: E.per100(*x) for n, x in sy.items()}
    every20 = all(per[c]["v4"]["error_rate"] is not None and per[c]["v4"]["error_rate"] <= 20 for c in FIRST)
    pareto_types = {c: bool(per[c]["v4"]["error_rate"] <= per[c]["v3"]["error_rate"]) for c in FIRST}
    adopt = bool(tests["K25-H1"]["final"] == "supported" and tests["K25-H2"]["verdict"] != "broken")
    rep.update({"units": len(q), "questions": len(set(q)), "pooled": pooled, "per_type": per, "tests": tests,
                "every_type_within_20": bool(every20), "type_error_not_above_v3": pareto_types,
                "saif_goal_met": bool(adopt and all(pareto_types.values())),
                "adoption": {"adopt_v4": adopt, "answer_all_beats_plain": bool(tests["K25-H3"]["final"] == "supported" and tests["K25-H4"]["final"] == "supported")},
                "auroc": {"S3_first": E19.auc(S3[[i for i in evi if T["ci"][i] == 0]], W[[i for i in evi if T["ci"][i] == 0]]),
                          "S5_first": E19.auc(S5[[i for i in evi if T["ci"][i] == 0]], W[[i for i in evi if T["ci"][i] == 0]]),
                          "S3_all": E19.auc(S3[evi], W[evi]), "S5_all": E19.auc(S5[evi], W[evi])},
                "agree_rate_eval": {"right": float(xag[evi][~W[evi]].mean()), "wrong": float(xag[evi][W[evi]].mean())}})
    return rep, {"U5": U5, "U3": U3, "sy": sy}


def checker_checks(T, rows, eval_splits):
    ev = [i for i in range(len(T["key"])) if T["split"][i] in eval_splits]
    got = [rows[T["ckey"][i]] for i in ev if T["ckey"][i] in rows]
    miss = len(ev) - len(got)
    bad = float(np.mean([not (r.get("prefix_ok", False) and r.get("finite", False)) for r in got])) if got else 1.0
    return {"eval_candidates": len(ev), "missing_checker": miss, "bad_share": bad, "pass": bool(miss == 0 and bad <= 0.01)}


def times(U, sy, metas, cmetas):
    tq = K22.times(U, sy, metas)
    if tq is None:
        return None
    so = float(np.median([m["sec_own"] for m in cmetas])); sc = float(np.median([m["sec_check"] for m in cmetas]))
    fl = np.asarray(U["flag"], bool); n = np.where(fl, np.asarray(U["ncn"], float), np.asarray(U["ncf"], float))
    return {"v3_mean_sec_per_photo": tq["v3_mean_sec_per_photo"], "checker_sec_own": so, "checker_sec_check": sc,
            "v4_mean_sec_per_photo": tq["v3_mean_sec_per_photo"] + float(np.mean(so + sc * n))}


def _f(x, d=1):
    return "–" if x is None else f"{x:.{d}f}"


def report_md(r):
    L = ["# K25 report: DAU-VLM v4 (v3 + a second model as checker)", "",
         "Read by `docs/K25_DAUVLM_V4_PREDECLARATION.md`. All numbers *(measured)*. Per 100 = per 100 first photos.", "",
         f"Cutoffs recomputed on TRAIN: v3 {r['t3']:.6f}, v4 {r['t5']:.6f} (pre-declared 0.405464 / 0.446893). "
         f"CONFIRM-4: {r['questions']} never-used questions × 4 = {r['units']} first photos.", "",
         "| Condition | System | Right | Wrong | Not answered | New photos | Error rate | Wilson 95% |", "|---|---|---|---|---|---|---|---|"]
    names = (("plain", "Plain Qwen"), ("v3", "DAU-VLM v3"), ("v4", "DAU-VLM v4"), ("v3_all", "v3 answer-all"), ("v4_all", "v4 answer-all"))
    for c in FIRST + ["pooled"]:
        P = r["per_type"][c] if c != "pooled" else r["pooled"]
        for s, lab in names:
            d = P[s]; wl = d.get("wilson95")
            L.append(f"| {c} | {lab} | {_f(d['right'])} | {_f(d['wrong'])} | {_f(d['none'])} | {_f(d['requests'])} | {_f(d['error_rate'])}% | "
                     f"{'[' + _f(wl[0]) + ', ' + _f(wl[1]) + ']' if wl else '–'} |")
    T = r["tests"]
    L += ["", "| Test | Difference per 100 | 95% CI | one-sided p | Reading |", "|---|---|---|---|---|"]
    for h, lab in (("K25-H1", "right, v4 − v3"), ("K25-H3", "right, v4 answer-all − plain"), ("K25-H4", "wrong, plain − v4 answer-all"),
                   ("v4_minus_plain_right", "right, v4 − plain (descriptive)"), ("v4_minus_v3_wrong", "wrong, v4 − v3 (descriptive)")):
        x = T[h]
        L.append(f"| {h if h.startswith('K25') else '–'} {lab} | {_f(x['delta_per100'], 2)} | [{_f(x['ci95'][0], 2)}, {_f(x['ci95'][1], 2)}] | "
                 f"{x['p_one_sided']:.4f} | {x.get('final', x['verdict'])} |")
    e = T["K25-H2"]
    L += ["", f"K25-H2: v4 error {_f(e['error_rate'])}% ({e['wrong']}/{e['answered']}), Wilson [{_f(e['wilson95'][0])}, {_f(e['wilson95'][1])}] → **{e['verdict']}**.", "",
          f"Every photo type within 20%: **{r['every_type_within_20']}**. Type error not above v3's: " +
          ", ".join(f"{c} {v}" for c, v in r["type_error_not_above_v3"].items()) + f". Saif's goal met: **{r['saif_goal_met']}**.", "",
          f"**Adoption:** {'v4 replaces v3' if r['adoption']['adopt_v4'] else 'v3 stays; v4 is a tested extension'}. "
          f"**Answer-everything claim:** {'supported' if r['adoption']['answer_all_beats_plain'] else 'not supported'}.", "",
          f"AUROC first answers S3 {_f(r['auroc']['S3_first'], 3)} → S5 {_f(r['auroc']['S5_first'], 3)}; all candidates {_f(r['auroc']['S3_all'], 3)} → {_f(r['auroc']['S5_all'], 3)}. "
          f"Checker agrees with right answers {100 * r['agree_rate_eval']['right']:.1f}%, wrong {100 * r['agree_rate_eval']['wrong']:.1f}%."]
    if r.get("times"):
        L.append(f"\nTime *(composed from measured medians)*: v3 {_f(r['times']['v3_mean_sec_per_photo'])} s, v4 {_f(r['times']['v4_mean_sec_per_photo'])} s per first photo.")
    if r.get("checker_own_accuracy_eval"):
        L.append("\nChecker's own answers on CONFIRM-4: " + ", ".join(f"{k} {_f(v['right_pct'])}%" for k, v in r["checker_own_accuracy_eval"].items()) + ".")
    return "\n".join(L) + "\n"


def run_all(out_dir, qroot, chk_train_root, chk_eval_root, b=D.B, parts=("fresh4a", "fresh4b"), expected=545 * 7):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    P = {p: E.load_part(E.INNOV / "K21_outputs" / p) for p in ("train_k20set", "train_new")}
    P.update({p: E.load_part(Path(qroot) / p) for p in parts})
    rowsK20 = E.K20E.load(E.INNOV / "K20_outputs")[0]
    stored = {r["key"]: r["lab"] for r in rowsK20 if r["lab"] is not None}
    T, J = E.build(P, stored)
    metas = [P[p]["meta"] for p in parts]
    for p in P.values():
        p["hid"].clear()
    ev_jobs = [r for r in J["jobs"].values() if r["split"] in parts]
    if len(ev_jobs) < expected:
        rep = {"stop": f"CONFIRM-4 incomplete: {len(ev_jobs)} of {expected} question-versions: resume"}
        (out / "K25_report.json").write_text(json.dumps(rep, indent=1)); print(rep["stop"]); return rep
    bad = [T["ckey"][i] for i in range(len(T["key"])) if T["split"][i] in parts and (not T["has_h"][i] or (T["finite"][i] and not T["labeled"][i]))]
    if bad:
        rep = {"stop": f"{len(bad)} CONFIRM-4 candidates lack features or a label: resume"}
        (out / "K25_report.json").write_text(json.dumps(rep, indent=1)); print(rep["stop"]); return rep
    tr_dirs = [Path(chk_train_root) / f"K24_checker_{p}_outputs" for p in ("train_k20set", "train_new")]
    ev_dirs = [Path(chk_eval_root) / f"K25_checker_{p}_outputs" for p in parts]
    chk = load_checker_dirs(tr_dirs + ev_dirs)
    cc = checker_checks(T, chk[0], parts)
    if not cc["pass"]:
        rep = {"stop": f"checker outputs incomplete or bad on CONFIRM-4: {cc}"}
        (out / "K25_report.json").write_text(json.dumps(rep, indent=1)); print(rep["stop"]); return rep
    rep, units = evaluate(T, J, chk, parts, b, "lave")
    if "stop" in rep:
        (out / "K25_report.json").write_text(json.dumps(rep, indent=1)); print(rep["stop"]); return rep
    rep["checker_checks"] = cc
    cmetas = [json.loads((d / "k24_meta.json").read_text()) for d in ev_dirs if (d / "k24_meta.json").exists()]
    rep["times"] = times(units["U5"], units["sy"], metas, cmetas) if cmetas else None
    Jl = {"jobs": {k: v for k, v in J["jobs"].items() if v["split"] in parts}, "refs": J["refs"]}
    rep["checker_own_accuracy_eval"] = C.own_accuracy(Jl, chk[1], chk[3])[0]
    U, sy = units["U5"], units["sy"]
    import csv
    with open(out / "K25_cases.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["item", "condition", "flag", "plain_wrong", "v3_path", "v3_wrong", "v4_path", "v4_wrong", "v4_all_wrong"])
        for n in range(len(U["sf0"])):
            w.writerow([int(U["item"][n]), U["cond"][n], int(U["flag"][n]), int(sy["plain"][1][n]), sy["v3"][0][n], int(sy["v3"][1][n]),
                        sy["v4"][0][n], int(sy["v4"][1][n]), int(sy["v4_all"][1][n])])
    try:
        vq, _ = evaluate(T, J, chk, parts, b, "vqa")
        rep["vqa_label"] = {k: v for k, v in vq.items() if k in ("t3", "t5", "pooled", "tests", "every_type_within_20", "adoption")}
    except Exception as ex:  # noqa: BLE001
        rep["vqa_label"] = {"error": repr(ex)}
    (out / "K25_report.json").write_text(json.dumps(rep, indent=1, default=float))
    (out / "K25_report.md").write_text(report_md(rep))
    print((out / "K25_report.md").read_text()); print(f"done {time.time() - t0:.0f}s")
    return rep


if __name__ == "__main__":
    a = sys.argv[1:]
    bb = int(a[a.index("--b") + 1]) if "--b" in a else D.B
    pp = tuple(a[a.index("--parts") + 1].split(",")) if "--parts" in a else ("fresh4a", "fresh4b")
    run_all(a[0], a[1], a[2], a[3], bb, pp, expected=(545 * 7 if pp == ("fresh4a", "fresh4b") else 0))
