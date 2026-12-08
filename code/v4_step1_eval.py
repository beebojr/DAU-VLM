"""V4 step 1 analysis (docs/V4_PLAN_2026-11-29.md §4): Gate B on TRAIN only, from the two K23 re-check outputs.

  python code/v4_step1_eval.py <out_dir> <K23_root> [--no-stop]

<K23_root> holds K23_recheck_train_k20set_outputs/ and K23_recheck_train_new_outputs/ (recheck.jsonl, rchk_*.npz,
judge_first.jsonl in the first, k23_meta.json).

1. Sanity (pre-declared stop): s1_tf from the re-check vs K21's stored s1_tf (median abs. difference must be <= 0.01),
   prefix mismatches <= 1% of answers; also reported: layer-20 answer-mean (64 dims) vs K21's stored fp16 values.
2. Check 0a, second half: fresh LAVE mark of TRAIN-K20's stored first answers vs the stored labels.
3. S4 = S3's inputs + v (log P(yes) - log P(no)) + three probe logits on the verification-position hidden states;
   S4-v = S3's inputs + v. Out of fold on TRAIN (5 folds grouped by question, seed 20261127).
4. Gate B: TRAIN held-out halves (v4_step0.heldout_halves, seed 20261129): best of S4 / S4-v minus S3 right per 100
   >= +1.5, pooled wrong-among-answered not higher by more than 0.5 points.
--no-stop runs past a failed sanity check (plumbing tests on simulated outputs only).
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
import k21_eval as E  # noqa: E402
import v4_step0 as S0  # noqa: E402

E19 = E.E19
PARTS = ("train_k20set", "train_new")
GATE_B_GAIN, GATE_B_ERR = 1.5, 0.5
S1_TOL, PREFIX_TOL = 0.01, 0.01


def load_recheck(root):
    rows, hver, m20 = {}, {}, {}
    for p in PARTS:
        d = Path(root) / f"K23_recheck_{p}_outputs"
        for l in open(d / "recheck.jsonl"):
            if l.strip():
                r = json.loads(l); rows[r["ckey"]] = r
        for s in sorted(d.glob("rchk_*.npz")):
            with np.load(s) as z:                       # read each array once per shard (as k21_eval.load_part)
                zc, zh, zm = z["ckeys"].tolist(), z["hver"], z["m20"]
            for k, ck in enumerate(zc):
                hver[ck] = zh[k]; m20[ck] = zm[k]
    jf = Path(root) / "K23_recheck_train_k20set_outputs" / "judge_first.jsonl"
    judge = {json.loads(l)["ckey"]: json.loads(l) for l in open(jf) if l.strip()} if jf.exists() else {}
    return rows, hver, m20, judge


def sanity(T, rows, m20, H_stored_l20):
    tri = [i for i, ck in enumerate(T["ckey"]) if ck in rows]
    d_s1 = np.array([abs(rows[T["ckey"][i]].get("s1_tf_v", np.nan) - T["s1"][i]) for i in tri], float)
    d_s1 = d_s1[np.isfinite(d_s1)]
    d_m = np.array([float(np.median(np.abs(m20[T["ckey"][i]] - H_stored_l20[i][:64].astype(np.float32)))) for i in tri if T["ckey"][i] in m20])
    pm = np.mean([not rows[T["ckey"][i]].get("prefix_ok", False) for i in tri]) if tri else 1.0
    train_ckeys = {T["ckey"][i] for i in range(len(T["ckey"])) if T["split"][i] in E.TRAIN_SPLITS}
    out = {"answers_rechecked": len(tri), "train_answers": len(train_ckeys), "missing": len(train_ckeys - set(rows)),
           "s1_median_abs_diff": float(np.median(d_s1)) if len(d_s1) else None, "s1_p99_abs_diff": float(np.percentile(d_s1, 99)) if len(d_s1) else None,
           "layer20_mean64_median_abs_diff": float(np.median(d_m)) if len(d_m) else None, "prefix_mismatch_share": float(pm)}
    out["pass"] = bool(out["missing"] == 0 and out["s1_median_abs_diff"] is not None and out["s1_median_abs_diff"] <= S1_TOL and pm <= PREFIX_TOL)
    return out


def remark_check(T, judge):
    """Fresh LAVE mark of stored first answers (score < 0.5 = wrong, as k06 labels) vs the stored label."""
    idx = {ck: i for i, ck in enumerate(T["ckey"])}
    agree = n = sw_jr = sr_jw = 0
    for ck, r in judge.items():
        i = idx.get(ck)
        if i is None or not T["labeled"][i]:
            continue
        new_wrong = r["score"] < 0.5
        n += 1
        if new_wrong == bool(T["wrong"][i]):
            agree += 1
        elif T["wrong"][i]:
            sw_jr += 1
        else:
            sr_jw += 1
    return {"pairs": n, "agree": 100 * agree / n if n else None, "stored_wrong_new_right": sw_jr, "stored_right_new_wrong": sr_jw,
            "note": "LAVE score only (k06 labels also use exact match; the stored label can be right by exact match alone)"}


def oof_stack_cols(V, T, extra):
    tri = V["tri"]; W = V["W"][tri].astype(int)
    Xs = np.column_stack([V["fit2"]["oof_layers"], E19.impute(T["s1"][tri], T["s1"][tri]), V["X5"][tri]] + [c[tri] for c in extra])
    folds = E._folds(W, [T["group"][i] for i in tri])
    oof = np.zeros(len(tri))
    for a, b in folds:
        oof[b] = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(Xs[a], W[a]).predict_proba(Xs[b])[:, 1]
    S = np.full(len(T["key"]), np.inf); S[tri] = oof
    return S, oof


def main(out_dir, root, stop=True):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    T, J = S0.load_all(train_only=True)
    V = S0.fit_v3(T, J)
    assert abs(V["t3"] - 0.40549) < 1e-3, "v3 refit does not reproduce K22's cutoff: STOP"
    rows, hver, m20, judge = load_recheck(root)
    r = {"t3": V["t3"], "sanity": sanity(T, rows, m20, T["H"][:, 2, :64]), "remark_0a": remark_check(T, judge)}
    T["H"] = None; V["fit3"] = None                                            # free memory: not needed below
    print("sanity", r["sanity"], flush=True)
    if stop and not r["sanity"]["pass"]:
        (out / "v4_step1.json").write_text(json.dumps(r, indent=1, default=float)); print("SANITY FAILED: Track B stops (plan §4)"); return r
    tri = V["tri"]; W = V["W"]
    v = np.array([rows.get(ck, {}).get("v", np.nan) for ck in T["ckey"]], float)
    v = E19.impute(v, v[tri])
    dim = next(iter(hver.values())).shape
    Hv = np.stack([hver.get(T["ckey"][i], np.zeros(dim, np.float16)) for i in tri]); hver.clear()
    fitv = E.fit_s2(Hv, T["s1"][tri], W[tri], [T["group"][i] for i in tri])        # its probes' out-of-fold logits
    del Hv
    vl = np.zeros((len(T["key"]), 3)); vl[tri] = fitv["oof_layers"]
    S4v, oof4v = oof_stack_cols(V, T, [v])
    S4, oof4 = oof_stack_cols(V, T, [v, vl[:, 0], vl[:, 1], vl[:, 2]])
    y = W[tri].astype(bool); first = T["ci"][tri] == 0
    r["auroc"] = {name: {"all": E19.auc(s, y), "first": E19.auc(s[first], y[first])}
                  for name, s in (("S3", V["S3"][tri]), ("S4-v", oof4v), ("S4", oof4),
                                  ("v alone (higher = says no)", -v[tri]), ("verification probe alone (layer 20)", vl[tri, 2]))}
    print("auroc", r["auroc"], flush=True)
    res = {"S3": S0.heldout_halves(T, J, V, V["S3"]), "S4-v": S0.heldout_halves(T, J, V, S4v), "S4": S0.heldout_halves(T, J, V, S4)}
    base = np.array(res["S3"]["rights"])
    for k in ("S4-v", "S4"):
        d = np.array(res[k]["rights"]) - base
        res[k]["minus_S3_right"] = {"mean": float(d.mean()), "min": float(d.min()), "max": float(d.max())}
    best = max(("S4-v", "S4"), key=lambda k: res[k]["minus_S3_right"]["mean"])
    gain = res[best]["minus_S3_right"]["mean"]; derr = res[best]["error_rate"] - res["S3"]["error_rate"]
    r["gate_B"] = {"variant": best, "gain": gain, "error_change": derr, "pass": bool(gain >= GATE_B_GAIN and derr <= GATE_B_ERR),
                   "rule": f"best of S4 / S4-v minus S3 right per 100 >= {GATE_B_GAIN} on TRAIN held-out halves, pooled error not higher by more than {GATE_B_ERR}"}
    for k in res.values():
        k.pop("rights", None)
    r["heldout_halves"] = res
    (out / "v4_step1.json").write_text(json.dumps(r, indent=1, default=float))
    (out / "v4_step1.md").write_text(report_md(r))
    print((out / "v4_step1.md").read_text()); print(f"done {time.time() - t0:.0f}s")
    return r


def _f(x, d=1):
    return "–" if x is None else f"{x:.{d}f}"


def report_md(r):
    s = r["sanity"]; m = r["remark_0a"]
    L = ["# V4 step 1: does asking Qwen \"is your answer correct?\" add right answers? (TRAIN only)", "",
         "Read by `docs/V4_PLAN_2026-11-29.md` §4. All numbers *(measured)*.", "",
         f"**Sanity:** {s['answers_rechecked']} of {s['train_answers']} TRAIN answers re-checked (missing {s['missing']}); s1_tf median abs. difference "
         f"{_f(s['s1_median_abs_diff'], 4)} (99th pct {_f(s['s1_p99_abs_diff'], 4)}); layer-20 answer mean (64 dims) median abs. difference "
         f"{_f(s['layer20_mean64_median_abs_diff'], 4)}; prefix mismatches {100 * s['prefix_mismatch_share']:.2f}% → **{'pass' if s['pass'] else 'FAIL'}**.", "",
         f"**Check 0a (fresh mark of stored first answers):** {m['pairs']} answers, agreement {_f(m['agree'])}% "
         f"(stored wrong / new right {m['stored_wrong_new_right']}, stored right / new wrong {m['stored_right_new_wrong']}).", "",
         "| Self-check | AUROC all answers | AUROC first answers |", "|---|---|---|"]
    for k, v in r["auroc"].items():
        L.append(f"| {k} | {_f(v['all'], 3)} | {_f(v['first'], 3)} |")
    L += ["", "| TRAIN held-out halves (mean of 30) | Right | Wrong | Wrong among answered | − S3 right | clear | blurred | covered | dark |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, v in r["heldout_halves"].items():
        L.append(f"| {k} | {_f(v['right'])} | {_f(v['wrong'])} | {_f(v['error_rate'])}% | {_f(v.get('minus_S3_right', {}).get('mean'), 2)} | " +
                 " | ".join(f"{_f(v['per_type'][t]['right'])} / {_f(v['per_type'][t]['error_rate'])}%" for t in S0.TYPES) + " |")
    g = r["gate_B"]
    L += ["", f"**Gate B: {'PASS' if g['pass'] else 'FAIL'}** — {g['variant']}: {_f(g['gain'], 2)} right per 100, error change {_f(g['error_change'], 2)} points ({g['rule']})."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], stop="--no-stop" not in a)
