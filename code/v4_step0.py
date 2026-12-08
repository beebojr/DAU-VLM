"""V4 step 0 (docs/V4_PLAN_2026-11-29.md §3): checks 0a-0d and Gate A on stored data. CPU only.

  python code/v4_step0.py <out_dir>

0a  why TRAIN (out of fold) sits near 19% at v3's cutoff while held-out questions sit near 16%:
    (i) risk per TRAIN split; (ii) do stored first-answer labels (K06b/K09/K12/K14) agree with K21's judge on the same
    question and the same normalised answer text?
0b  4-way photo-type check (clear / blurred / covered / dark) on the layer-8 image mean of first photos.
0c  Track A simulation on CAL (K21 TEST-fresh + K22 CONFIRM; seen, used only as calibration data): 30 halvings by
    question; per-type cutoffs certified on one half (LTT, alpha 0.20, delta 0.10), measured on the other; v3 on the
    same halves. Gate A.
0d  cheap S3 tweaks on TRAIN only (held-out halves): number words / plurals in the agreement normalisation; the photo
    check's score as a stacker input. Kept only if >= +1.0 right per 100.
Writes v4_step0.json, v4_step0.md and v4_cache.npz (S3 scores, flags, type predictions) to <out_dir>.
"""
from __future__ import annotations

import json
import re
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
import k22_eval as K22  # noqa: E402

E19 = E.E19
CAL = ("fresh2", "fresh3a", "fresh3b")
TESTB = ("partB",)
TYPES = ["clean", "blur", "occlude", "lowlight"]
HALF_SEED = 20261129
N_HALVES = 30
GATE_A_GAIN, GATE_D_GAIN = 2.0, 1.0


# ----------------------------------------------------------------------------- loading and v3 refit (as k22_eval)
def load_all(train_only=False):
    names = ("train_k20set", "train_new") if train_only else E.PARTS
    parts = {p: E.load_part(E.INNOV / "K21_outputs" / p) for p in names}
    if not train_only:
        parts.update({p: E.load_part(E.INNOV / "K22_outputs" / p) for p in K22.CONF})
    rows = E.K20E.load(E.INNOV / "K20_outputs")[0]
    stored = {r["key"]: r["lab"] for r in rows if r["lab"] is not None}
    T, J = E.build(parts, stored)
    for p in parts.values():
        p["hid"].clear()
    return T, J


def fit_v3(T, J):
    W = T["wrong"]
    X5 = K22.agreement(T, J)
    is_tr = np.array([s in E.TRAIN_SPLITS for s in T["split"]]) & T["ok"] & T["labeled"]
    is_ev = ~np.array([s in E.TRAIN_SPLITS for s in T["split"]]) & T["ok"] & T["labeled"]
    tri, evi = np.where(is_tr)[0], np.where(is_ev)[0]
    fit2 = E.fit_s2(T["H"][tri], T["s1"][tri], W[tri], [T["group"][i] for i in tri])
    fit3 = K22.fit_s3(fit2, T["s1"][tri], X5[tri], W[tri], [T["group"][i] for i in tri])
    S3 = np.full(len(W), np.inf)
    S3[tri] = fit3["oof"]
    if len(evi):
        S3[evi] = K22.score_s3(fit2, fit3, T["H"][evi], T["s1"][evi], X5[evi])
    pc = E.fit_pc(J)
    tr_jobs = [k for k, r in J["jobs"].items() if r["split"] in E.TRAIN_SPLITS]
    ev_jobs = [k for k, r in J["jobs"].items() if r["split"] not in E.TRAIN_SPLITS]
    flag = {**E.flags_for(pc, J, tr_jobs, use_oof=True), **E.flags_for(pc, J, ev_jobs)}
    first_tr = np.array([i for i in tri if T["ci"][i] == 0])
    U3 = E.units(T, J, S3, W, flag, E.TRAIN_SPLITS)
    t3, _ = K22.certify_safe(U3, np.quantile(S3[first_tr], E.GRID_LEVELS))
    return {"W": W, "X5": X5, "tri": tri, "evi": evi, "fit2": fit2, "fit3": fit3, "S3": S3, "pc": pc, "flag": flag,
            "t3": t3, "first_tr": first_tr}


def sub(U, m):
    m = np.asarray(m, bool)
    return {k: (np.asarray(v)[m] if not isinstance(v, list) else [x for x, y in zip(v, m) if y]) for k, v in U.items()}


def rates(path, wr, req, cond=None):
    d = E.per100(path, wr, req)
    out = {"right": d["right"], "wrong": d["wrong"], "answered": d["answered"], "error_rate": d["error_rate"] or 0.0,
           "requests": d["requests"]}
    if cond is not None:
        cond = np.asarray(cond)
        out["per_type"] = {}
        for c in TYPES:
            m = cond == c
            dc = E.per100(path[m], wr[m], req[m])
            out["per_type"][c] = {"right": dc["right"], "error_rate": dc["error_rate"] or 0.0, "n_answered": int((path[m] != "none").sum())}
    return out


# ----------------------------------------------------------------------------- 0a
def _norm(a):
    return K22._norm(a)


def check_0a(T, J, V):
    W = V["W"]
    U3 = E.units(T, J, V["S3"], W, V["flag"], E.TRAIN_SPLITS)
    p, w, rq = K22.safe(U3, V["t3"])
    split = np.array(U3["split"])
    risk = {}
    for sp in ("fresh", "partA", "new"):
        m = split == sp
        if m.any():
            d = rates(p[m], w[m], rq[m])
            risk[sp] = {"units": int(m.sum()), "plain_error": 100 * float(np.mean(U3["wf0"][m])), **d}
    # (ii) label consistency: same question (group), same normalised text, different photo version
    by_group = {}
    for i in range(len(T["key"])):
        if T["labeled"][i]:
            by_group.setdefault((T["group"][i], _norm(T["text"][i])), []).append(i)
    given = {k for k, r in J["jobs"].items() if r.get("a0_given")}
    res = {}
    for name, sel in (("TRAIN-K20 stored first answer vs K21 judge", lambda i: T["ci"][i] == 0 and T["key"][i] in given),
                      ("control: TRAIN-new first answer vs K21 judge", lambda i: T["ci"][i] == 0 and T["split"][i] == "new")):
        agree = disagree = stored_wrong_judge_right = stored_right_judge_wrong = 0
        by_version = {}
        for i in range(len(T["key"])):
            if not (T["labeled"][i] and sel(i)):
                continue
            others = [o for o in by_group[(T["group"][i], _norm(T["text"][i]))]
                      if T["key"][o] != T["key"][i] and not (T["ci"][o] == 0 and T["key"][o] in given)]
            if not others:
                continue
            o = others[0]
            v = T["key"][i].split("|")[2]
            bv = by_version.setdefault(v, [0, 0])
            if bool(W[i]) == bool(W[o]):
                agree += 1; bv[0] += 1
            else:
                disagree += 1; bv[1] += 1
                if W[i] and not W[o]:
                    stored_wrong_judge_right += 1
                else:
                    stored_right_judge_wrong += 1
        n = agree + disagree
        res[name] = {"pairs": n, "agree": 100 * agree / n if n else None, "first_says_wrong_other_says_right": stored_wrong_judge_right,
                     "first_says_right_other_says_wrong": stored_right_judge_wrong,
                     "by_version": {v: {"pairs": a + b, "disagree_pct": 100 * b / (a + b)} for v, (a, b) in sorted(by_version.items())}}
    return {"risk_at_t3_by_train_split": risk, "label_consistency": res}


# ----------------------------------------------------------------------------- 0b
def type_check(J):
    keys = [k for k, r in J["jobs"].items() if r["split"] in ("fresh", "new") and r["version"] in TYPES and k in J["img"]]
    X = np.stack([J["img"][k] for k in keys]).astype(np.float32)
    y = np.array([TYPES.index(J["jobs"][k]["version"]) for k in keys])
    groups = [f"{J['jobs'][k]['split']}|{J['jobs'][k]['item']}" for k in keys]
    folds = E._folds(y, groups)
    oof = np.zeros(len(y), int)
    for a, b in folds:
        oof[b] = E19.pipe(E.C_PROBE, X.shape[1], len(a)).fit(X[a], y[a]).predict(X[b])
    model = E19.pipe(E.C_PROBE, X.shape[1], len(y)).fit(X, y)
    pred = dict(zip(keys, (TYPES[i] for i in oof)))
    others = [k for k, r in J["jobs"].items() if r["split"] not in ("fresh", "new") and r["version"] in TYPES and k in J["img"]]
    if others:
        pr = model.predict(np.stack([J["img"][k] for k in others]).astype(np.float32))
        pred.update(dict(zip(others, (TYPES[i] for i in pr))))
    conf = np.zeros((4, 4), int)
    for t_, p_ in zip(y, oof):
        conf[t_, p_] += 1
    acc = {}
    for name, sp in (("TRAIN (out of fold)", ("fresh", "new")), ("CAL", CAL), ("TEST-B", TESTB)):
        ks = [k for k in pred if J["jobs"][k]["split"] in sp]
        acc[name] = 100 * float(np.mean([pred[k] == J["jobs"][k]["version"] for k in ks])) if ks else None
    return pred, {"accuracy": acc, "confusion_train_oof (rows true, cols predicted)": {TYPES[i]: conf[i].tolist() for i in range(4)}}


# ----------------------------------------------------------------------------- 0c
def per_type_cutoffs(U, ptype, grid):
    t = {}
    for c in TYPES:
        m = ptype == c
        t[c] = K22.certify_safe(sub(U, m), grid)[0] if m.any() else -np.inf
    return t


def apply_per_type(U, ptype, t):
    tt = np.array([t[c] for c in ptype])
    fl = np.asarray(U["flag"], bool)
    s = np.where(fl, U["snm"], U["sfm"]); w = np.where(fl, U["wnm"], U["wfm"])
    ans = s <= tt
    return np.where(ans, np.where(fl, "new", "first"), "none").astype(object), w & ans, fl.copy()


def check_0c(T, J, V, pred):
    S3, W = V["S3"], V["W"]
    U = E.units(T, J, S3, W, V["flag"], CAL)
    ptype = np.array([pred.get(k, "clean") for k in U["fkey"]])
    cond = np.array(U["cond"])
    qs = np.array(U["q"]); uq = np.unique(qs)
    first_idx = np.array([i for i in range(len(T["key"])) if T["split"][i] in CAL and T["ci"][i] == 0 and T["ok"][i] and T["labeled"][i]])
    first_q = np.array([T["group"][i] for i in first_idx])
    rng = np.random.default_rng(HALF_SEED)
    out = {"v3": [], "A": [], "single_cal": []}
    tvals = []
    for _ in range(N_HALVES):
        half = set(rng.choice(uq, len(uq) // 2, replace=False))
        m = np.array([q in half for q in qs])
        gm = np.array([q in half for q in first_q])
        grid = np.quantile(S3[first_idx[gm]], E.GRID_LEVELS)
        Ua, Ub = sub(U, m), sub(U, ~m)
        t = per_type_cutoffs(Ua, ptype[m], grid); tvals.append(t)
        tsingle = K22.certify_safe(Ua, grid)[0]
        out["A"].append(rates(*apply_per_type(Ub, ptype[~m], t), cond[~m]))
        out["v3"].append(rates(*K22.safe(Ub, V["t3"]), cond[~m]))
        out["single_cal"].append(rates(*K22.safe(Ub, tsingle), cond[~m]))

    def summ(lst):
        s = {k: float(np.mean([x[k] for x in lst])) for k in ("right", "wrong", "answered", "error_rate", "requests")}
        s["per_type"] = {c: {"right": float(np.mean([x["per_type"][c]["right"] for x in lst])),
                             "error_rate": float(np.mean([x["per_type"][c]["error_rate"] for x in lst])),
                             "share_halves_over_20": float(np.mean([x["per_type"][c]["error_rate"] > 20 for x in lst]))} for c in TYPES}
        return s
    S = {k: summ(v) for k, v in out.items()}
    gain = [a["right"] - b["right"] for a, b in zip(out["A"], out["v3"])]
    S["A_minus_v3_right"] = {"mean": float(np.mean(gain)), "min": float(np.min(gain)), "max": float(np.max(gain))}
    S["cutoffs_mean"] = {c: float(np.mean([t[c] for t in tvals])) for c in TYPES}
    ok_gain = S["A_minus_v3_right"]["mean"] >= GATE_A_GAIN
    ok_types = all(S["A"]["per_type"][c]["error_rate"] <= 20 and S["A"]["per_type"][c]["share_halves_over_20"] <= 0.10 for c in TYPES)
    S["gate_A"] = {"gain_ok": bool(ok_gain), "types_ok": bool(ok_types), "pass": bool(ok_gain and ok_types),
                   "rule": f"mean gain >= {GATE_A_GAIN} right per 100 and every type mean error <= 20% with <= 10% of halves over 20%"}
    # descriptive: full-CAL per-type cutoffs applied to TEST-B (seen) and the CAL fit itself
    grid_all = np.quantile(S3[first_idx], E.GRID_LEVELS)
    t_all = per_type_cutoffs(U, ptype, grid_all)
    Ub = E.units(T, J, S3, W, V["flag"], TESTB)
    pb = np.array([pred.get(k, "clean") for k in Ub["fkey"]])
    S["full_CAL_cutoffs"] = t_all
    S["TEST-B_descriptive"] = {"A": rates(*apply_per_type(Ub, pb, t_all), Ub["cond"]), "v3": rates(*K22.safe(Ub, V["t3"]), Ub["cond"])}
    return S


# ----------------------------------------------------------------------------- 0d
NUM = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8",
       "nine": "9", "ten": "10", "eleven": "11", "twelve": "12"}


def norm2(a):
    a = _norm(a)
    out = []
    for w in a.split():
        w = NUM.get(w, w)
        if len(w) > 3 and w.endswith("es") and w[-3] in "sxz":
            w = w[:-2]
        elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return " ".join(out)


def vote_with(T, J, nf):
    v = np.zeros(len(T["key"]))
    for k, idx in J["cands"].items():
        j = J["jobs"].get(k, {})
        ans = [a for a in [nf(j.get("a0"))] + [nf(s) for s in j.get("samples", [])] if a]
        for i in idx:
            c = nf(T["text"][i])
            v[i] = sum(a == c for a in ans) / max(len(ans), 1)
    return v


def heldout_halves(T, J, V, S, seed=HALF_SEED):
    """Train-only held-out-halves protocol (as v3_explore2): certify on one half of TRAIN questions, measure on the other."""
    U = E.units(T, J, S, V["W"], V["flag"], E.TRAIN_SPLITS)
    first = V["first_tr"]
    grid = np.quantile(S[first], E.GRID_LEVELS)
    qs = np.array(U["q"]); uq = np.unique(qs); rng = np.random.default_rng(seed)
    acc = []
    for _ in range(N_HALVES):
        half = set(rng.choice(uq, len(uq) // 2, replace=False)); m = np.array([q in half for q in qs])
        t = K22.certify_safe(sub(U, m), grid)[0]
        Ub = sub(U, ~m)
        acc.append(rates(*K22.safe(Ub, t), Ub["cond"]))
    return {"right": float(np.mean([a["right"] for a in acc])), "wrong": float(np.mean([a["wrong"] for a in acc])),
            "error_rate": float(np.mean([a["error_rate"] for a in acc])),
            "per_type": {c: {"right": float(np.mean([a["per_type"][c]["right"] for a in acc])),
                             "error_rate": float(np.mean([a["per_type"][c]["error_rate"] for a in acc]))} for c in TYPES},
            "rights": [a["right"] for a in acc]}


def oof_stack(V, T, extra_cols):
    tri = V["tri"]; W = V["W"][tri].astype(int)
    Xs = np.column_stack([V["fit2"]["oof_layers"], E19.impute(T["s1"][tri], T["s1"][tri]), V["X5"][tri]] + [c[tri] for c in extra_cols])
    folds = E._folds(W, [T["group"][i] for i in tri])
    oof = np.zeros(len(tri))
    for a, b in folds:
        oof[b] = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(Xs[a], W[a]).predict_proba(Xs[b])[:, 1]
    S = np.full(len(T["key"]), np.inf); S[tri] = oof
    return S


def check_0d(T, J, V):
    base = heldout_halves(T, J, V, V["S3"])
    res = {"S3 (v3)": base}
    # tweak 1: vote share with number words / plurals (replaces feature 1)
    X5b = V["X5"].copy(); X5b[:, 0] = vote_with(T, J, norm2)
    Vb = dict(V, X5=X5b)
    res["S3 + number/plural normalisation"] = heldout_halves(T, J, V, oof_stack(Vb, T, []))
    # tweak 2: photo-check score of the candidate's own photo version as a stacker input (out of fold on TRAIN)
    pc = V["pc"]
    sc = np.zeros(len(T["key"]))
    for i, k in enumerate(T["key"]):
        sc[i] = pc["oof_by_key"].get(k, np.nan) if k in pc["oof_by_key"] else np.nan
    need = [k for k in set(T["key"]) if k not in pc["oof_by_key"] and k in J["img"]]
    if need:
        dv = dict(zip(need, E._dec(pc["model"], np.stack([J["img"][k] for k in need]))))
        for i, k in enumerate(T["key"]):
            if k in dv:
                sc[i] = dv[k]
    sc = E19.impute(sc, sc)
    res["S3 + photo-check score"] = heldout_halves(T, J, V, oof_stack(V, T, [sc]))
    for k in list(res)[1:]:
        d = np.array(res[k]["rights"]) - np.array(base["rights"])
        res[k]["minus_S3_right"] = {"mean": float(d.mean()), "min": float(d.min()), "max": float(d.max())}
        res[k]["kept"] = bool(d.mean() >= GATE_D_GAIN)
    return res


# ----------------------------------------------------------------------------- report
def _f(x, d=1):
    return "–" if x is None else f"{x:.{d}f}"


def report_md(r):
    L = ["# V4 step 0: checks on stored data", "", "Read by `docs/V4_PLAN_2026-11-29.md` §3. All numbers *(measured)* on stored K21/K22 data. "
         f"v3 refit check: cutoff {r['t3']:.4f} (K22: 0.4055).", ""]
    a = r["0a"]
    L += ["## 0a. TRAIN vs held-out questions", "", "| TRAIN split | units | plain Qwen wrong | v3 right | v3 wrong among answered |", "|---|---|---|---|---|"]
    for sp, d in a["risk_at_t3_by_train_split"].items():
        L.append(f"| {sp} | {d['units']} | {_f(d['plain_error'])}% | {_f(d['right'])} | {_f(d['error_rate'])}% |")
    L += ["", "| Label pairs (same question, same normalised answer, another photo version) | pairs | agree | first wrong / other right | first right / other wrong |", "|---|---|---|---|---|"]
    for n, d in a["label_consistency"].items():
        L.append(f"| {n} | {d['pairs']} | {_f(d['agree'])}% | {d['first_says_wrong_other_says_right']} | {d['first_says_right_other_says_wrong']} |")
    for n, d in a["label_consistency"].items():
        L.append(f"\n{n}, disagreement by photo version: " + ", ".join(f"{v} {_f(x['disagree_pct'])}% of {x['pairs']}" for v, x in d["by_version"].items()))
    b = r["0b"]
    L += ["", "## 0b. Photo-type check", "", "Accuracy: " + ", ".join(f"{k} {_f(v)}%" for k, v in b["accuracy"].items()) + ".", "",
          "Confusion (TRAIN out of fold; rows true, columns predicted clean/blur/occlude/lowlight): " +
          "; ".join(f"{k} {v}" for k, v in b["confusion_train_oof (rows true, cols predicted)"].items()) + "."]
    c = r["0c"]
    L += ["", "## 0c. Track A: one certified cutoff per photo type (CAL halves; seen data used as calibration)", "",
          "| Per 100 (held-out halves, mean of 30) | Right | Wrong | Wrong among answered | clear right / err | blurred | covered | dark |", "|---|---|---|---|---|---|---|---|"]
    for k, lab in (("v3", "v3 (TRAIN cutoff)"), ("single_cal", "one cutoff certified on CAL"), ("A", "Track A: per-type cutoffs on CAL")):
        d = c[k]
        L.append(f"| {lab} | {_f(d['right'])} | {_f(d['wrong'])} | {_f(d['error_rate'])}% | " +
                 " | ".join(f"{_f(d['per_type'][t]['right'])} / {_f(d['per_type'][t]['error_rate'])}% (>20% in {100 * d['per_type'][t]['share_halves_over_20']:.0f}% of halves)" for t in TYPES) + " |")
    g = c["A_minus_v3_right"]
    L += ["", f"Track A − v3 right per 100: mean {_f(g['mean'], 2)} (min {_f(g['min'], 2)}, max {_f(g['max'], 2)}). "
          f"**Gate A: {'PASS' if c['gate_A']['pass'] else 'FAIL'}** ({c['gate_A']['rule']}).", "",
          "Full-CAL per-type cutoffs: " + ", ".join(f"{t} {v:.4f}" for t, v in c["full_CAL_cutoffs"].items()) + f" (v3: {r['t3']:.4f}).", ""]
    tb = c["TEST-B_descriptive"]
    L.append(f"TEST-B (seen, descriptive): v3 right {_f(tb['v3']['right'])}, error {_f(tb['v3']['error_rate'])}%; "
             f"Track A right {_f(tb['A']['right'])}, error {_f(tb['A']['error_rate'])}%; per type (A): " +
             ", ".join(f"{t} {_f(tb['A']['per_type'][t]['right'])} / {_f(tb['A']['per_type'][t]['error_rate'])}%" for t in TYPES) + ".")
    d = r["0d"]
    L += ["", "## 0d. Cheap self-check tweaks (TRAIN held-out halves)", "", "| Self-check | Right | Wrong among answered | − S3 right (mean) | kept |", "|---|---|---|---|---|"]
    for k, v in d.items():
        L.append(f"| {k} | {_f(v['right'])} | {_f(v['error_rate'])}% | {_f(v.get('minus_S3_right', {}).get('mean'), 2)} | {v.get('kept', '–')} |")
    return "\n".join(L) + "\n"


def main(out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    T, J = load_all()
    V = fit_v3(T, J)
    print(f"v3 refit: t3 {V['t3']:.6f} ({time.time() - t0:.0f}s)", flush=True)
    assert abs(V["t3"] - 0.40549) < 1e-3, "v3 refit does not reproduce K22's cutoff: STOP"
    r = {"t3": V["t3"]}
    r["0a"] = check_0a(T, J, V); print("0a done", flush=True)
    pred, r["0b"] = type_check(J); print("0b done", r["0b"]["accuracy"], flush=True)
    r["0c"] = check_0c(T, J, V, pred); print("0c done", r["0c"]["gate_A"], flush=True)
    r["0d"] = check_0d(T, J, V); print("0d done", flush=True)
    np.savez_compressed(out / "v4_cache.npz", S3=V["S3"], ckey=np.array(T["ckey"]), t3=V["t3"],
                        flag_keys=np.array(list(V["flag"])), flag_vals=np.array(list(V["flag"].values())),
                        type_keys=np.array(list(pred)), type_vals=np.array(list(pred.values())))
    for k in r["0d"].values():
        k.pop("rights", None)
    (out / "v4_step0.json").write_text(json.dumps(r, indent=1, default=float))
    (out / "v4_step0.md").write_text(report_md(r))
    print((out / "v4_step0.md").read_text()); print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1])
