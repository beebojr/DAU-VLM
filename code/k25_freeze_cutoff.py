"""Computes the V4 (S5) TRAIN-certified cutoff and TRAIN readings recorded in docs/K25_DAUVLM_V4_PREDECLARATION.md (run 2026-11-30)."""
import sys, json, numpy as np
sys.path.insert(0, "code")
import k21_eval as E, k22_eval as K22, v4_step0 as S0, v4_step1_eval as S1, v4_trackc_eval as C
T, J = S0.load_all(train_only=True); V = S0.fit_v3(T, J); T["H"] = None; V["fit3"] = None
rows, own, hchk, judge, meta = C.load_checker("results/innovation/K24_checker")
tri = V["tri"]; W = V["W"]
get = lambda f: np.array([rows.get(ck, {}).get(f, np.nan) for ck in T["ckey"]], float)
xv, xs1 = get("xv"), get("xs1"); xv = E.E19.impute(xv, xv[tri]); xs1 = E.E19.impute(xs1, xs1[tri])
xag = np.array([float(bool(own.get(k, {}).get("own")) and K22._norm(own[k]["own"]) == K22._norm(t)) for k, t in zip(T["key"], T["text"])])
dim = next(iter(hchk.values())).shape
Hc = np.stack([hchk.get(T["ckey"][i], np.zeros(dim, np.float16)) for i in tri]); hchk.clear()
fitc = E.fit_s2(Hc, T["s1"][tri], W[tri], [T["group"][i] for i in tri]); del Hc
pl = np.zeros((len(T["key"]), 2)); pl[tri] = fitc["oof_layers"]
S5, oof = S1.oof_stack_cols(V, T, [xv, xs1, xag, pl[:, 0], pl[:, 1]])
first = np.array([i for i in tri if T["ci"][i] == 0])
U = E.units(T, J, S5, W, V["flag"], E.TRAIN_SPLITS)
t5, trace = K22.certify_safe(U, np.quantile(S5[first], E.GRID_LEVELS))
r = S0.rates(*K22.safe(U, t5), U["cond"]); ra = S0.rates(*K22.answer_all(U), U["cond"])
r3 = S0.rates(*K22.safe(E.units(T, J, V["S3"], W, V["flag"], E.TRAIN_SPLITS), V["t3"]), U["cond"])
print("t5", repr(t5), "| t3", V["t3"]); print("LTT trace end", trace[-2:])
print("TRAIN (out of fold, full TRAIN cutoff): V4 safe", {k: round(v, 2) for k, v in r.items() if k != "per_type"}, {k: (round(v['right'],1), round(v['error_rate'],1)) for k, v in r["per_type"].items()})
print("TRAIN v3 safe", {k: round(v, 2) for k, v in r3.items() if k != "per_type"}, {k: (round(v['right'],1), round(v['error_rate'],1)) for k, v in r3["per_type"].items()})
print("TRAIN V4 answer-all right", round(ra["right"], 2))
