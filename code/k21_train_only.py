"""TRAIN-only part of k21_eval (pre-declaration §4: S2, photo check, certification, stop rule, collapse rule). No TEST data."""
import sys, json, time, warnings
warnings.simplefilter("ignore")
sys.path.insert(0, "/home/claude/ws/code")
import numpy as np
import k21_eval as E
t0 = time.time()
R = E.INNOV / "K21_outputs"
parts = {p: E.load_part(R / p) for p in ("train_k20set", "train_new")}
rows = E.K20E.load(E.INNOV / "K20_outputs")[0]
stored = {r["key"]: r["lab"] for r in rows if r["lab"] is not None}
T, J = E.build(parts, stored)
for p in parts.values(): p["hid"].clear()
print("candidates", len(T["key"]), "labeled", int(T["labeled"].sum()), "ok", int(T["ok"].sum()), f"{time.time()-t0:.0f}s", flush=True)
out = {}
for label in ("lave", "vqa"):
    W = T["wrong"] if label == "lave" else T["wrong_vqa"]
    tri = np.where(T["ok"] & T["labeled"])[0]
    fit = E.fit_s2(T["H"][tri], T["s1"][tri], W[tri], [T["group"][i] for i in tri])
    S = np.full(len(T["key"]), np.inf); S[tri] = fit["oof"]
    pc = E.fit_pc(J)
    flag = E.flags_for(pc, J, list(J["jobs"]), use_oof=True)
    trj = [r for r in J["jobs"].values() if "failed" not in r]
    two = float(np.mean([r.get("n_cands", 0) >= 2 for r in trj]))
    first = [i for i in tri if T["ci"][i] == 0]
    grid = np.quantile(S[first], E.GRID_LEVELS)
    U = E.units(T, J, S, W, flag, E.TRAIN_SPLITS)
    t_no, _ = E.certify(U, grid, False); t_re, _ = E.certify(U, grid, True)
    p_no, p_re = E.per100(*E.policy(U, t_no, False)), E.per100(*E.policy(U, t_re, True))
    plain = E.per100(np.full(len(U["sf0"]), "first", dtype=object), U["wf0"], np.zeros(len(U["sf0"]), bool))
    out[label] = {"n_candidates": fit["n"], "train_error_all_candidates": fit["train_error"], "oof_auroc_S2_all": fit["oof_auroc"],
                  "oof_auroc_layers": fit["oof_auroc_layers"], "oof_auroc_S2_first": E.E19.auc(S[first], W[first]),
                  "photo_check_auroc": pc["oof_auroc"], "photo_check_used": pc["used"], "two_plus": two, "units": len(U["sf0"]),
                  "t_without": t_no, "t_with": t_re, "without": p_no, "with": p_re, "plain": plain,
                  "ceiling_first_photo": 100 * float(U["ceil_f"].mean()), "ceiling_first_or_new": 100 * float(U["ceil_fn"].mean()),
                  "gain": p_re["right"] - p_no["right"], "reanswer_used": (two >= E.COLLAPSE) and (p_re["right"] - p_no["right"] >= E.STOP_GAIN)}
    print(label, json.dumps(out[label], default=float)[:1500], f"{time.time()-t0:.0f}s", flush=True)
json.dump(out, open(R / "TRAIN_ONLY_stop_rule.json", "w"), indent=1, default=float)
