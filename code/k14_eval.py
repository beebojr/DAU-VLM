"""K14: read the cause-aware confirmation run by the frozen rules (docs/K14_CAUSE_AWARE_PREDECLARATION.md, amendment 1).

  python code/k14_eval.py <out_dir> <K12_outputs> <K14_runs_root>

<K14_runs_root> holds K14_<variant>_outputs folders (blur and blur05 for stage 1; occlude, occ025, lowlight, dark060 for
stage 2). Nothing is fitted: U, t, detector D1 (frozen_detector.json) and D2 (frozen_detector_v2.json) are frozen.
A retake of a clean picture returns the same clean picture (stated limit in the pre-declaration).
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cause_router as CR  # noqa: E402
import decision_policy as D  # noqa: E402
import detector_v2 as V  # noqa: E402
import freeze_detector as FD  # noqa: E402
import innov_eval3 as E3  # noqa: E402
import innov_eval4 as E4  # noqa: E402
import quality_v2 as Q  # noqa: E402
import run_decision as R  # noqa: E402

ROOT = HERE.parent
D1_PATH = ROOT / "results/innovation/frozen_detector.json"
D2_PATH = ROOT / "results/innovation/frozen_detector_v2.json"
PAIRS = {"blur": "blur05", "occlude": "occ025", "lowlight": "dark060"}   # shown -> retake
POLS = ("P0", "P2", "RA", "RC1", "RC2", "RO", "RC1_D2")


def holm(pvals, alpha=0.05):
    """Holm step-down; returns {name: rejected?}."""
    order = sorted(pvals, key=pvals.get); out = {}; still = True
    for i, k in enumerate(order):
        still = still and pvals[k] <= alpha / (len(order) - i)
        out[k] = still
    return out


def decide_all(clean, shown, retake, f1, f2, t, conds):
    """Per condition, outcome (+1/-1/0) and request per question for every policy. clean/shown/retake: (U, right)."""
    per = {}
    for c in ("clean", *conds):
        U, Rr = clean if c == "clean" else shown[c]
        Ur, Rrt = clean if c == "clean" else retake[c]          # a clean case's retake is the same picture
        n = len(U); dmg = np.full(n, c != "clean")
        a = CR.decide(U, Rr, Ur, Rrt, f1[c], dmg, t)
        b = CR.decide(U, Rr, Ur, Rrt, f2[c], dmg, t)
        per[c] = {**{p: a[p] for p in CR.POLS}, "RC1_D2": b["RC1"]}
    return per


def evaluate(clean, shown, retake, f1, f2, t, conds, b=D.B, label="clean + blur"):
    per = decide_all(clean, shown, retake, f1, f2, t, conds)
    cs = ("clean", *conds); n = len(clean[0])
    O = {p: np.stack([per[c][p]["outcome"] for c in cs], 1) for p in POLS}
    Rq = {p: np.stack([per[c][p]["request"] for c in cs], 1) for p in POLS}
    res = {"stream": label, "conditions": list(cs), "n_questions": n, "per_condition": {}, "pooled": {}, "requests": {},
           "flags_D1": {c: int(np.sum(f1[c])) for c in cs}, "flags_D2": {c: int(np.sum(f2[c])) for c in cs}}
    for c in cs:
        res["per_condition"][c] = {}
        for p in POLS:
            m = CR.measures(per[c][p]["outcome"], per[c][p]["request"])
            if m["answered"]:
                m["risk_wilson95"] = list(CR.E3wilson(m["wrong"], m["answered"]))
            res["per_condition"][c][p] = m
    for p in POLS:
        res["pooled"][p] = CR.measures(O[p].ravel(), Rq[p].ravel())
        if p != "P2":
            res["requests"][p] = V.request_counts(O[p].ravel(), Rq[p].ravel(), O["P2"].ravel())
    idx = D._boot_idx(n, b)
    cp = lambda p, k: 100 * (O[p][k] == 1).mean()  # noqa: E731

    def risk_c(p, c, k):
        o = per[c][p]["outcome"][k]; a = o != 0
        return (o[a] == -1).mean() if a.any() else np.nan

    def boot(f):
        v = np.array([f(k) for k in idx]); v = v[~np.isnan(v)]
        return v, [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    T = {}
    d1 = cp("RC1", slice(None)) - cp("P2", slice(None)); v1, ci1 = boot(lambda k: cp("RC1", k) - cp("P2", k))
    T["H1"] = {"delta_right_per_100": float(d1), "ci95": ci1, "p_one_sided": float((v1 <= 0).mean()),
               "verdict": "supported" if ci1[0] > 0 else "directional" if d1 > 0 else "not supported"}
    if "blur" in conds:
        m = res["per_condition"]["blur"]["RC1"]; r, top = m["risk"], m.get("risk_wilson95", [None, None])[1]
        full = slice(None)
        # amendment 2: non-inferiority against the clean rule on the same questions (margin +0.05)
        d2 = risk_c("RC1", "blur", full) - risk_c("P2", "clean", full)
        _, ci2 = boot(lambda k: risk_c("RC1", "blur", k) - risk_c("P2", "clean", k))
        T["H2"] = {"risk_RC1_blur": r, "risk_P2_clean": res["per_condition"]["clean"]["P2"]["risk"],
                   "risk_P2_blur": res["per_condition"]["blur"]["P2"]["risk"], "delta": float(d2), "ci95": ci2,
                   "verdict": "kept" if ci2[1] < 0.05 else "kept (point only)" if d2 < 0.05 else "broken"}
        T["H2_absolute_descriptive"] = {"risk_RC1_blur": r, "wilson_upper": top,
                                        "verdict": ("kept" if r is not None and r <= 0.20 and top <= 0.25 else
                                                    "kept (point only)" if r is not None and r <= 0.20 else "broken")}
        d3 = risk_c("RA", "blur", full) - risk_c("RC1", "blur", full)
        v3, ci3 = boot(lambda k: risk_c("RA", "blur", k) - risk_c("RC1", "blur", k))
        T["H3"] = {"risk_RA_blur": float(risk_c("RA", "blur", full)), "risk_RC1_blur": float(risk_c("RC1", "blur", full)),
                   "delta": float(d3), "ci95": ci3, "p_one_sided": float((v3 <= 0).mean()),
                   "verdict": "supported" if ci3[0] > 0 else "directional" if d3 > 0 else "not supported"}
        hz = holm({"H1": T["H1"]["p_one_sided"], "H3": T["H3"]["p_one_sided"]})
        T["holm"] = hz
        h1, h2, h3 = T["H1"]["verdict"], T["H2"]["verdict"], T["H3"]["verdict"]
        res["overall"] = ("the cause-aware rule is confirmed" if h1 == "supported" and h2.startswith("kept")
                          and h3 in ("supported", "directional") else
                          "asking for a new photo helps (no claim that the cause check adds safety)"
                          if h1 == "supported" else "not confirmed: the pilot's gain came from the perfect retake")
    for a, bb in (("RC1", "RA"), ("RC1_D2", "P2"), ("RC1_D2", "RC1"), ("RC2", "P2"), ("RO", "P2")):
        dd = cp(a, slice(None)) - cp(bb, slice(None)); _, ci = boot(lambda k: cp(a, k) - cp(bb, k))
        T[f"{a}_minus_{bb}"] = {"delta_right_per_100": float(dd), "ci95": ci}
    gap = cp("RO", slice(None)) - cp("P2", slice(None))
    T["gap_closed"] = float(d1 / gap) if gap else None
    T["needless_per_100_clean"] = {p: res["per_condition"]["clean"][p]["requests_per_100"] for p in ("RC1", "RC1_D2")}
    res["tests"] = T
    return res


# ----------------------------------------------------------------------------- loading real runs
def _frozen_U(d):
    fz = E4.frozen()
    s, ra, _, ex, items = R.load_d02(d, d, "lave")
    U = E3.apply_lr(fz["U"], np.column_stack([s[k] for k in fz["signals_full"]]).astype(float))
    return U, np.asarray(ra, bool), items, fz["t_answer"]


def _quality(d):
    rows = list(csv.DictReader(open(Path(d) / "k14_quality.csv")))
    return {(int(r["item"]), r["tag"]): [float(r[k]) for k in Q.FEATURES] for r in rows}


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(k12_dir, root):
    root = Path(root)
    Uc, Rc, items, t = _frozen_U(k12_dir)
    d1 = json.loads(D1_PATH.read_text()); d2 = json.loads(D2_PATH.read_text())
    shown, retake, f1, f2 = {}, {}, {}, {}
    conds = [c for c, rt in PAIRS.items() if (root / f"K14_{c}_outputs").exists() and (root / f"K14_{rt}_outputs").exists()]
    assert "blur" in conds, "stage 1 (K14_blur_outputs and K14_blur05_outputs) is required"
    qual = {}
    for c in conds:
        U, Rr, it, _ = _frozen_U(root / f"K14_{c}_outputs"); assert it == items, f"{c}: questions differ from K12"
        Ur, Rrt, it2, _ = _frozen_U(root / f"K14_{PAIRS[c]}_outputs"); assert it2 == items, f"{PAIRS[c]}: questions differ"
        shown[c], retake[c] = (U, Rr), (Ur, Rrt)
        qual[c] = _quality(root / f"K14_{c}_outputs")
    qc = qual["blur"]
    Xc = np.array([qc[(i, "clean")] for i in items])
    f1["clean"], f2["clean"] = FD.predict(d1, Xc) != "clean", V.flags(d2, Xc)
    for c in conds:
        Xs = np.array([qual[c][(i, "shown")] for i in items])
        f1[c], f2[c] = FD.predict(d1, Xs) != "clean", V.flags(d2, Xs)
    meta = {"t": t, "frozen_detector_sha256": _sha(D1_PATH), "frozen_detector_v2_sha256": _sha(D2_PATH),
            "conditions_found": conds}
    return (Uc, Rc), shown, retake, f1, f2, t, conds, meta


def report(primary, pooled, meta):
    f = lambda x: "—" if x is None else f"{x:.3f}"  # noqa: E731
    L = ["# K14: cause-aware decision on fresh questions with imperfect retakes", "",
         "Rules: `docs/K14_CAUSE_AWARE_PREDECLARATION.md` (frozen before any K14 run; amendment 1 adds RC1-D2 as secondary). "
         f"Cutoff t = {meta['t']:.4f}; detectors D1 sha256 {meta['frozen_detector_sha256'][:12]}…, "
         f"D2 {meta['frozen_detector_v2_sha256'][:12]}…. Conditions found: {', '.join(meta['conditions_found'])}.", ""]
    for r in [primary] + ([pooled] if pooled else []):
        L += [f"## Stream: {r['stream']} ({r['n_questions']} questions × {len(r['conditions'])})", "",
              "Flags D1: " + ", ".join(f"{c} {v}" for c, v in r["flags_D1"].items()) +
              " | D2: " + ", ".join(f"{c} {v}" for c, v in r["flags_D2"].items()), "",
              "| Policy | right per 100 | coverage | risk | requests per 100 | useful | harmful | neutral |", "|---|---|---|---|---|---|---|---|"]
        for p in POLS:
            m = r["pooled"][p]; q = r["requests"].get(p, {"useful": 0, "harmful": 0, "neutral": 0})
            L.append(f"| {p} | {m['correct_per_100']:.1f} | {m['coverage']:.3f} | {f(m['risk'])} | {m['requests_per_100']:.1f} | "
                     f"{q['useful']} | {q['harmful']} | {q['neutral']} |")
        L += ["", "| Policy | " + " | ".join(r["conditions"]) + " |", "|---|" + "---|" * len(r["conditions"])]
        for p in POLS:
            L.append(f"| {p} | " + " | ".join(
                f"{r['per_condition'][c][p]['correct_per_100']:.1f} / {f(r['per_condition'][c][p]['risk'])} / "
                f"{r['per_condition'][c][p]['requests_per_100']:.0f}" for c in r["conditions"]) + " |")
        L.append("")
    T = primary["tests"]
    L += ["## Pre-declared readings (primary stream)", "",
          f"- **K14-H1** RC1 − P2, right per 100: {T['H1']['delta_right_per_100']:+.1f} [{T['H1']['ci95'][0]:+.1f}, "
          f"{T['H1']['ci95'][1]:+.1f}] → **{T['H1']['verdict']}** (Holm: {'rejected' if T['holm']['H1'] else 'not rejected'})",
          f"- **K14-H2** (amendment 2) RC1 risk on blur {f(T['H2']['risk_RC1_blur'])} − clean rule's risk "
          f"{f(T['H2']['risk_P2_clean'])} = {T['H2']['delta']:+.3f} [{T['H2']['ci95'][0]:+.3f}, {T['H2']['ci95'][1]:+.3f}] "
          f"(margin +0.05) → **{T['H2']['verdict']}**; accept-or-abstain on blur {f(T['H2']['risk_P2_blur'])}",
          f"- Absolute check, descriptive: RC1 blur risk ≤ 0.20 → {T['H2_absolute_descriptive']['verdict']} "
          f"(Wilson top {f(T['H2_absolute_descriptive']['wilson_upper'])})",
          f"- **K14-H3** risk RA − RC1 on blur: {T['H3']['delta']:+.3f} [{T['H3']['ci95'][0]:+.3f}, {T['H3']['ci95'][1]:+.3f}] "
          f"→ **{T['H3']['verdict']}** (Holm: {'rejected' if T['holm']['H3'] else 'not rejected'})",
          f"- **Overall:** {primary['overall']}", "",
          "Descriptive (right per 100, 95% CI): " + "; ".join(
              f"{k.replace('_minus_', ' − ')} {T[k]['delta_right_per_100']:+.1f} [{T[k]['ci95'][0]:+.1f}, {T[k]['ci95'][1]:+.1f}]"
              for k in ("RC1_minus_RA", "RC1_D2_minus_P2", "RC1_D2_minus_RC1", "RC2_minus_P2", "RO_minus_P2")),
          f"Gap closed: {f(T['gap_closed'])}. Needless requests per 100 clean pictures: RC1 "
          f"{T['needless_per_100_clean']['RC1']:.1f}, RC1-D2 {T['needless_per_100_clean']['RC1_D2']:.1f}."]
    return "\n".join(L) + "\n"


def main(argv):
    od = Path(argv[1]); od.mkdir(parents=True, exist_ok=True)
    clean, shown, retake, f1, f2, t, conds, meta = load(argv[2], argv[3])
    primary = evaluate(clean, shown, retake, f1, f2, t, ["blur"], label="clean + blur (primary)")
    pooled = (evaluate(clean, shown, retake, f1, f2, t, conds, label="all conditions (secondary)")
              if len(conds) > 1 else None)
    (od / "K14_report.json").write_text(json.dumps({"meta": meta, "primary": primary, "pooled": pooled}, indent=1))
    (od / "K14_report.md").write_text(report(primary, pooled, meta))
    print(report(primary, pooled, meta)); print("K14_EVAL_OK")


if __name__ == "__main__":
    main(sys.argv)
