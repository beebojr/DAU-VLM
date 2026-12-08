"""V4 Track C validity checks (TRAIN only, run 2026-11-30 after Gate C passed, before K25 was written): shuffled-checker
controls and the contribution of each checker signal. Results: results/innovation/V4_explore/v4_trackc_checks.md."""
import sys, json, numpy as np
sys.path.insert(0, "code")
import k21_eval as E, k22_eval as K22, v4_step0 as S0, v4_step1_eval as S1, v4_trackc_eval as C
T, J = S0.load_all(train_only=True); V = S0.fit_v3(T, J); T["H"] = None; V["fit3"] = None
rows, own, hchk, judge, meta = C.load_checker("results/innovation/K24_checker")
tri = V["tri"]; W = V["W"]
get = lambda f: np.array([rows.get(ck, {}).get(f, np.nan) for ck in T["ckey"]], float)
xv, xs1 = get("xv"), get("xs1"); xv = E.E19.impute(xv, xv[tri]); xs1 = E.E19.impute(xs1, xs1[tri])
xag = np.array([float(bool(own.get(k, {}).get("own")) and K22._norm(own[k]["own"]) == K22._norm(t)) for k, t in zip(T["key"], T["text"])])
rng = np.random.default_rng(7)
def run(name, cols):
    S, _ = S1.oof_stack_cols(V, T, cols); h = S0.heldout_halves(T, J, V, S)
    U = E.units(T, J, S, W, V["flag"], E.TRAIN_SPLITS); pa = E.per100(*K22.answer_all(U))
    print(f"{name:45s} held-out right {h['right']:.2f} err {h['error_rate']:.2f}% | answer-all right {pa['right']:.2f}", flush=True)
U3 = E.units(T, J, V["S3"], W, V["flag"], E.TRAIN_SPLITS); print("S3 answer-all right", round(E.per100(*K22.answer_all(U3))["right"], 2))
run("S5-light (real)", [xv, xs1, xag])
p = rng.permutation(len(T["key"]))
run("S5-light, checker values shuffled across answers", [xv[p], xs1[p], xag[p]])
# shuffle within question-version (keeps per-photo level, breaks which answer gets which)
idx = np.arange(len(T["key"])); 
for k, ii in J["cands"].items():
    ii = np.array(ii); idx[ii] = rng.permutation(ii)
run("S5-light, shuffled within each photo", [xv[idx], xs1[idx], xag[idx]])
run("S3 + xv only", [xv]); run("S3 + xs1 only", [xs1]); run("S3 + xagree only", [xag])
