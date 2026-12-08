"""V4 Track C analysis (docs/V4_TRACKC_CHECKER_PLAN_2026-11-29.md §4–5): Gate C on TRAIN only, from the two K24
checker outputs.

  python code/v4_trackc_eval.py <out_dir> <K24_root> [--no-stop]

<K24_root> holds K24_checker_train_k20set_outputs/ and K24_checker_train_new_outputs/ (checker.jsonl, own.jsonl,
chk_*.npz, judge_own.jsonl, k24_meta.json).

1. Stops (pre-declared): any TRAIN candidate missing; more than 1% of candidates with a prefix mismatch or non-finite.
2. Descriptive: the checker's own accuracy (LAVE + exact match, as k06 labels) by split and photo version; its accuracy
   on val-split clear questions (Part A) vs train-split clear questions (K12 fresh, TRAIN-new) = contamination check.
3. S5-light = S3's inputs + xv + xs1 + xagree; S5 = S5-light + two probe logits on the checker's last-position hidden
   states (layers 16, 24). Out of fold on TRAIN (5 folds grouped by question, seed 20261127).
4. Gate C: TRAIN held-out halves (v4_step0.heldout_halves, seed 20261129): best of S5 / S5-light minus S3 right per 100
   >= +1.5, pooled wrong-among-answered not higher by more than 0.5 points.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.simplefilter("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k21_eval as E  # noqa: E402
import k22_eval as K22  # noqa: E402
import v4_step0 as S0  # noqa: E402
import v4_step1_eval as S1  # noqa: E402
from k06_vse_rep import labels as k06_labels  # noqa: E402

E19 = E.E19
PARTS = ("train_k20set", "train_new")
GATE_GAIN, GATE_ERR, BAD_TOL = 1.5, 0.5, 0.01


def load_checker(root):
    rows, own, hchk, judge, meta = {}, {}, {}, {}, {}
    for p in PARTS:
        d = Path(root) / f"K24_checker_{p}_outputs"
        for l in open(d / "checker.jsonl"):
            if l.strip():
                r = json.loads(l); rows[r["ckey"]] = r
        for l in open(d / "own.jsonl"):
            if l.strip():
                r = json.loads(l); own[r["key"]] = r
        for s in sorted(d.glob("chk_*.npz")):
            with np.load(s) as z:                       # each array read once per shard
                zc, zh = z["ckeys"].tolist(), z["hchk"]
            for k, ck in enumerate(zc):
                hchk[ck] = zh[k]
        jf = d / "judge_own.jsonl"
        if jf.exists():
            for l in open(jf):
                if l.strip():
                    r = json.loads(l); judge[r["key"]] = r
        mf = d / "k24_meta.json"
        if mf.exists():
            meta[p] = json.loads(mf.read_text())
    return rows, own, hchk, judge, meta


def checks(T, rows):
    tr = [i for i in range(len(T["key"])) if T["split"][i] in E.TRAIN_SPLITS]
    missing = sum(T["ckey"][i] not in rows for i in tr)
    got = [rows[T["ckey"][i]] for i in tr if T["ckey"][i] in rows]
    pm = float(np.mean([not r.get("prefix_ok", False) for r in got])) if got else 1.0
    nf = float(np.mean([not r.get("finite", False) for r in got])) if got else 1.0
    return {"train_answers": len(tr), "missing": missing, "prefix_mismatch_share": pm, "non_finite_share": nf,
            "pass": bool(missing == 0 and pm <= BAD_TOL and nf <= BAD_TOL)}


def own_accuracy(J, own, judge):
    """Checker's own answers labelled as k06 labels (LAVE score + exact match on the references)."""
    out = {}
    for k, r in own.items():
        j = J["jobs"].get(k)
        if j is None:
            continue
        g = k.rsplit("|", 1)[0]
        jr = judge.get(k)
        if not r.get("own") or jr is None or g not in J["refs"]:
            lab = True
        else:
            lab = bool(k06_labels(r["own"], J["refs"][g], jr["score"])["error"])
        out.setdefault((j["split"], j["version"]), []).append(lab)
    tab = {f"{sp}|{v}": {"n": len(x), "right_pct": 100 * (1 - float(np.mean(x)))} for (sp, v), x in sorted(out.items())}
    va = out.get(("partA", "clean"), []); trn = out.get(("fresh", "clean"), []) + out.get(("new", "clean"), [])
    return tab, {"val_clear_right_pct": 100 * (1 - float(np.mean(va))) if va else None,
                 "train_clear_right_pct": 100 * (1 - float(np.mean(trn))) if trn else None, "n_val": len(va), "n_train": len(trn)}


def main(out_dir, root, stop=True):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    T, J = S0.load_all(train_only=True)
    V = S0.fit_v3(T, J)
    assert abs(V["t3"] - 0.40549) < 1e-3, "v3 refit does not reproduce K22's cutoff: STOP"
    T["H"] = None; V["fit3"] = None
    rows, own, hchk, judge, meta = load_checker(root)
    r = {"t3": V["t3"], "checks": checks(T, rows), "run_facts": meta}
    print("checks", r["checks"], flush=True)
    if stop and not r["checks"]["pass"]:
        (out / "v4_trackc.json").write_text(json.dumps(r, indent=1, default=float)); print("STOP (plan §5)"); return r
    r["own_accuracy"], r["contamination"] = own_accuracy(J, own, judge)
    tri = V["tri"]; W = V["W"]
    get = lambda f: np.array([rows.get(ck, {}).get(f, np.nan) for ck in T["ckey"]], float)  # noqa: E731
    xv, xs1 = get("xv"), get("xs1")
    xv = E19.impute(xv, xv[tri]); xs1 = E19.impute(xs1, xs1[tri])
    xagree = np.array([float(bool(own.get(k, {}).get("own")) and K22._norm(own[k]["own"]) == K22._norm(t))
                       for k, t in zip(T["key"], T["text"])])
    dim = next(iter(hchk.values())).shape
    Hc = np.stack([hchk.get(T["ckey"][i], np.zeros(dim, np.float16)) for i in tri]); hchk.clear()
    fitc = E.fit_s2(Hc, T["s1"][tri], W[tri], [T["group"][i] for i in tri]); del Hc
    pl = np.zeros((len(T["key"]), dim[0])); pl[tri] = fitc["oof_layers"]
    S5l, oof5l = S1.oof_stack_cols(V, T, [xv, xs1, xagree])
    S5, oof5 = S1.oof_stack_cols(V, T, [xv, xs1, xagree] + [pl[:, i] for i in range(dim[0])])
    y = W[tri].astype(bool); first = T["ci"][tri] == 0
    r["auroc"] = {n: {"all": E19.auc(s, y), "first": E19.auc(s[first], y[first])} for n, s in
                  (("S3", V["S3"][tri]), ("S5-light", oof5l), ("S5", oof5), ("checker says no (−xv) alone", -xv[tri]),
                   ("checker likelihood (−xs1) alone", -xs1[tri]), ("checker disagrees (1 − xagree) alone", 1 - xagree[tri]),
                   ("checker probe alone (layer 24)", pl[tri, -1]))}
    r["agree_rate"] = {"all": float(xagree[tri].mean()), "right_answers": float(xagree[tri][~y].mean()), "wrong_answers": float(xagree[tri][y].mean())}
    print("auroc", r["auroc"], flush=True)
    res = {"S3": S0.heldout_halves(T, J, V, V["S3"]), "S5-light": S0.heldout_halves(T, J, V, S5l), "S5": S0.heldout_halves(T, J, V, S5)}
    base = np.array(res["S3"]["rights"])
    for k in ("S5-light", "S5"):
        d = np.array(res[k]["rights"]) - base
        res[k]["minus_S3_right"] = {"mean": float(d.mean()), "min": float(d.min()), "max": float(d.max())}
    best = max(("S5-light", "S5"), key=lambda k: res[k]["minus_S3_right"]["mean"])
    gain = res[best]["minus_S3_right"]["mean"]; derr = res[best]["error_rate"] - res["S3"]["error_rate"]
    r["gate_C"] = {"variant": best, "gain": gain, "error_change": derr, "pass": bool(gain >= GATE_GAIN and derr <= GATE_ERR),
                   "rule": f"best of S5 / S5-light minus S3 right per 100 >= {GATE_GAIN} on TRAIN held-out halves, pooled error not higher by more than {GATE_ERR}"}
    for k in res.values():
        k.pop("rights", None)
    r["heldout_halves"] = res
    (out / "v4_trackc.json").write_text(json.dumps(r, indent=1, default=float))
    (out / "v4_trackc.md").write_text(report_md(r))
    print((out / "v4_trackc.md").read_text()); print(f"done {time.time() - t0:.0f}s")
    return r


def _f(x, d=1):
    return "–" if x is None else f"{x:.{d}f}"


def report_md(r):
    c = r["checks"]; m = r["contamination"]; a = r["agree_rate"]
    L = ["# V4 Track C: a second model (Idefics3-8B-Llama3) as checker — TRAIN only", "",
         "Read by `docs/V4_TRACKC_CHECKER_PLAN_2026-11-29.md`. All numbers *(measured)*.", "",
         f"**Checks:** {c['train_answers'] - c['missing']} of {c['train_answers']} TRAIN answers checked; prefix mismatches "
         f"{100 * c['prefix_mismatch_share']:.2f}%, non-finite {100 * c['non_finite_share']:.2f}% → **{'pass' if c['pass'] else 'STOP'}**.", "",
         f"**The checker's own answers** (clear photos): val split (Part A) {_f(m['val_clear_right_pct'])}% right (n {m['n_val']}), "
         f"train split {_f(m['train_clear_right_pct'])}% right (n {m['n_train']}) — contamination check (plan §2).", "",
         f"Checker's own answer equals Qwen's candidate: {100 * a['all']:.1f}% of candidates; {100 * a['right_answers']:.1f}% of right ones, "
         f"{100 * a['wrong_answers']:.1f}% of wrong ones.", "",
         "| Self-check | AUROC all answers | AUROC first answers |", "|---|---|---|"]
    for k, v in r["auroc"].items():
        L.append(f"| {k} | {_f(v['all'], 3)} | {_f(v['first'], 3)} |")
    L += ["", "| TRAIN held-out halves (mean of 30) | Right | Wrong | Wrong among answered | − S3 right | clear | blurred | covered | dark |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, v in r["heldout_halves"].items():
        L.append(f"| {k} | {_f(v['right'])} | {_f(v['wrong'])} | {_f(v['error_rate'])}% | {_f(v.get('minus_S3_right', {}).get('mean'), 2)} | " +
                 " | ".join(f"{_f(v['per_type'][t]['right'])} / {_f(v['per_type'][t]['error_rate'])}%" for t in S0.TYPES) + " |")
    g = r["gate_C"]
    L += ["", f"**Gate C: {'PASS' if g['pass'] else 'FAIL'}** — {g['variant']}: {_f(g['gain'], 2)} right per 100, error change "
          f"{_f(g['error_change'], 2)} points ({g['rule']}).", "", "Own-answer accuracy by split and version: " +
          ", ".join(f"{k} {_f(v['right_pct'])}% (n {v['n']})" for k, v in r["own_accuracy"].items()) + "."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], stop="--no-stop" not in a)
