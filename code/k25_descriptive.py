"""K25 descriptive follow-up (written 2026-11-30, AFTER the single K25 scoring; nothing here changes any K25 reading).

Pre-declaration §5-§6 allow descriptive reporting. This script reuses k25_eval's exact loading and fitting (same S3, S5,
cutoffs, units) and adds, per photo type and pooled:
  A. how each first photo's outcome moved from v3 to v4 (right / wrong / not answered);
  B. paired bootstrap over questions (B = 10,000, decision_policy.BOOT_SEED) of v4 - v3 for right per 100, wrong per 100
     and the error rate (wrong / answered), so the per-type error changes can be read against chance;
  C. an equal-coverage comparison: v4's ranking cut where it answers exactly as many first photos as v3 does.
     That cut is chosen ON CONFIRM-4, so it is NOT a usable system and NOT a certified cutoff; it only shows whether
     S5 ranks answers better than S3 at the same amount of answering.

Usage: python code/k25_descriptive.py <out_dir> <K25_qwen_root> <K24_checker_root> <K25_checker_root>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decision_policy as D  # noqa: E402
import k21_eval as E  # noqa: E402
import k22_eval as K22  # noqa: E402
import k25_eval as K25  # noqa: E402

FIRST = ["clean", "blur", "occlude", "lowlight"]


def outcome(path, wr):
    return np.where(path == "none", "none", np.where(wr, "wrong", "right"))


def boot(q, sysA, sysB, mask, B=D.B):
    """Paired bootstrap over questions of A - B: right/100, wrong/100, error rate (ratio of sums)."""
    q = np.asarray(q)[mask]
    uq, inv = np.unique(q, return_inverse=True)
    def sums(s):
        p, w = s[0][mask], s[1][mask]
        a = (p != "none")
        return (np.bincount(inv, (a & ~w).astype(float), len(uq)), np.bincount(inv, (a & w).astype(float), len(uq)),
                np.bincount(inv, a.astype(float), len(uq)))
    rA, wA, aA = sums(sysA); rB, wB, aB = sums(sysB); n = np.bincount(inv, minlength=len(uq)).astype(float)
    idx = D._boot_idx(len(uq), B)
    def stat(r, w, a, ii):
        return 100 * r[ii].sum(-1) / n[ii].sum(-1), 100 * w[ii].sum(-1) / n[ii].sum(-1), 100 * w[ii].sum(-1) / a[ii].sum(-1)
    pt = [x - y for x, y in zip(stat(rA, wA, aA, np.arange(len(uq))), stat(rB, wB, aB, np.arange(len(uq))))]
    bs = [x - y for x, y in zip(stat(rA, wA, aA, idx), stat(rB, wB, aB, idx))]
    out = {}
    for name, p, v in zip(("right_per100", "wrong_per100", "error_rate_points"), pt, bs):
        out[name] = {"delta": float(p), "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
                     "share_le_0": float((v <= 0).mean())}
    return out


def main(out_dir, qroot, chk_train_root, chk_eval_root):
    parts = ("fresh4a", "fresh4b")
    P = {p: E.load_part(E.INNOV / "K21_outputs" / p) for p in ("train_k20set", "train_new")}
    P.update({p: E.load_part(Path(qroot) / p) for p in parts})
    rowsK20 = E.K20E.load(E.INNOV / "K20_outputs")[0]
    stored = {r["key"]: r["lab"] for r in rowsK20 if r["lab"] is not None}
    T, J = E.build(P, stored)
    for p in P.values():
        p["hid"].clear()
    tr_dirs = [Path(chk_train_root) / f"K24_checker_{p}_outputs" for p in ("train_k20set", "train_new")]
    ev_dirs = [Path(chk_eval_root) / f"K25_checker_{p}_outputs" for p in parts]
    chk = K25.load_checker_dirs(tr_dirs + ev_dirs)
    rep, units = K25.evaluate(T, J, chk, parts, 10, "lave")      # b only affects evaluate's own tests, not used here
    assert "stop" not in rep and abs(rep["t5"] - K25.T5_EXPECTED) < 1e-6 and abs(rep["t3"] - K25.T3_EXPECTED) < 1e-6
    U3, U5, sy = units["U3"], units["U5"], units["sy"]
    cond = np.array(U5["cond"]); q = U5["q"]
    o3, o4 = outcome(*sy["v3"][:2]), outcome(*sy["v4"][:2])
    res = {"t3": rep["t3"], "t5": rep["t5"], "reproduces_report": {}, "transitions": {}, "bootstrap_v4_minus_v3": {}, "equal_coverage": {}}
    # sanity: same per-type numbers as K25_report.json
    for c in FIRST + ["pooled"]:
        m = np.ones(len(cond), bool) if c == "pooled" else cond == c
        res["reproduces_report"][c] = {s: [round(100 * float((o == "right")[m].mean()), 4), round(100 * float((o == "wrong")[m].mean()), 4)]
                                       for s, o in (("v3", o3), ("v4", o4))}
        tab = {}
        for a in ("right", "wrong", "none"):
            for b in ("right", "wrong", "none"):
                tab[f"v3 {a} -> v4 {b}"] = int(((o3 == a) & (o4 == b) & m).sum())
        res["transitions"][c] = tab
        res["bootstrap_v4_minus_v3"][c] = boot(q, sy["v4"], sy["v3"], m)
    # C. equal coverage (descriptive; cut chosen on CONFIRM-4)
    fl = np.asarray(U5["flag"], bool)
    s5 = np.where(fl, U5["snm"], U5["sfm"]); w5 = np.where(fl, U5["wnm"], U5["wfm"])
    n3 = int((sy["v3"][0] != "none").sum())
    order = np.argsort(s5, kind="stable"); take = np.zeros(len(s5), bool); take[order[:n3]] = True
    eq = {}
    for c in FIRST + ["pooled"]:
        m = np.ones(len(cond), bool) if c == "pooled" else cond == c
        a3 = (sy["v3"][0] != "none") & m
        eq[c] = {"v3": {"answered": int(a3.sum()), "right_per100": 100 * float((a3 & ~sy["v3"][1]).sum() / m.sum()),
                        "wrong_per100": 100 * float((a3 & sy["v3"][1]).sum() / m.sum()),
                        "error_rate": 100 * float((a3 & sy["v3"][1]).sum() / max(a3.sum(), 1))},
                 "v4_same_count": {"answered": int((take & m).sum()), "right_per100": 100 * float((take & m & ~w5).sum() / m.sum()),
                                   "wrong_per100": 100 * float((take & m & w5).sum() / m.sum()),
                                   "error_rate": 100 * float((take & m & w5).sum() / max((take & m).sum(), 1))}}
    res["equal_coverage"] = {"note": "v4 cut chosen on CONFIRM-4 to answer as many first photos as v3 (descriptive only; not a system)",
                             "v4_cut_score": float(np.sort(s5)[n3 - 1]), "by_type": eq}
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "K25_descriptive.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main(*sys.argv[1:5])
