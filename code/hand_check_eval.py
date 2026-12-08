"""Part H: score the blind hand-check (docs/K18_FRESH_CONFIRM_PREDECLARATION.md, Amendment 1).

  python code/hand_check_eval.py <marked .xlsx> <hand_check_key.csv> <out_dir>

Agreement of each automatic label with the human mark, re-weighted to the K16+K17 pool (288 of 1,090 disagree).
'unsure' and blank rows are excluded and counted.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

P_DIS = 288 / 1090
B, SEED = 10_000, 20261018


def read_marks(xlsx):
    from openpyxl import load_workbook
    ws = load_workbook(xlsx, data_only=True)["Marking"]
    return {int(r[0]): (str(r[4]).strip().lower() if r[4] is not None else "")
            for r in ws.iter_rows(min_row=2, values_only=True) if r[0] is not None}


def score(marks, key, b=B, seed=SEED):
    rows = [(k["stratum"], int(k["lave_right"]), int(k["vqa_right"]), marks.get(int(k["row"]), "")) for k in key]
    use = [(s, l, v, m == "right") for s, l, v, m in rows if m in ("right", "wrong")]
    out = {"n_marked": len(use), "n_unsure": sum(m == "unsure" for *_, m in rows),
           "n_blank": sum(m == "" for *_, m in rows)}
    strata = {s: np.array([(l == h, v == h) for t, l, v, h in use if t == s], float).reshape(-1, 2)
              for s in ("disagree", "agree")}

    def weighted(sd, sa):
        md = sd.mean(axis=0) if len(sd) else np.full(2, np.nan)
        ma = sa.mean(axis=0) if len(sa) else np.full(2, np.nan)
        return P_DIS * md + (1 - P_DIS) * ma

    pt = weighted(strata["disagree"], strata["agree"])
    rng = np.random.default_rng(seed); bs = []
    for _ in range(b):
        sd, sa = strata["disagree"], strata["agree"]
        bs.append(weighted(sd[rng.integers(0, len(sd), len(sd))] if len(sd) else sd,
                           sa[rng.integers(0, len(sa), len(sa))] if len(sa) else sa))
    bs = np.array(bs)
    ci = lambda a: [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]  # noqa: E731
    out["lave"] = {"weighted_agreement": float(pt[0]), "ci95": ci(bs[:, 0]),
                   "on_disagreements": float(strata["disagree"][:, 0].mean()) if len(strata["disagree"]) else None}
    out["vqa"] = {"weighted_agreement": float(pt[1]), "ci95": ci(bs[:, 1]),
                  "on_disagreements": float(strata["disagree"][:, 1].mean()) if len(strata["disagree"]) else None}
    out["lave_minus_vqa"] = {"delta": float(pt[0] - pt[1]), "ci95": ci(bs[:, 0] - bs[:, 1])}
    out["human_right_rate_weighted"] = float(
        P_DIS * np.mean([h for t, *_, h in use if t == "disagree"] or [np.nan])
        + (1 - P_DIS) * np.mean([h for t, *_, h in use if t == "agree"] or [np.nan]))
    out["decision"] = ("LAVE stays primary; VQA accuracy reported as a sensitivity"
                       if pt[0] >= pt[1] else "LAVE and VQA accuracy co-primary; the 0.20 promise is not label-robust")
    return out


def report(r):
    f = lambda x: "—" if x is None else f"{x:.3f}"  # noqa: E731
    return "\n".join([
        "# Part H: blind hand-check of 200 VizWiz answers", "",
        f"Marked {r['n_marked']} (unsure {r['n_unsure']}, blank {r['n_blank']}). Weights: disagreements {P_DIS:.3f} of the pool.", "",
        "| Label | weighted agreement with human | 95% CI | agreement on disagreements |", "|---|---|---|---|",
        f"| LAVE | {f(r['lave']['weighted_agreement'])} | [{f(r['lave']['ci95'][0])}, {f(r['lave']['ci95'][1])}] | {f(r['lave']['on_disagreements'])} |",
        f"| VQA accuracy | {f(r['vqa']['weighted_agreement'])} | [{f(r['vqa']['ci95'][0])}, {f(r['vqa']['ci95'][1])}] | {f(r['vqa']['on_disagreements'])} |",
        "", f"LAVE − VQA: {r['lave_minus_vqa']['delta']:+.3f} [{r['lave_minus_vqa']['ci95'][0]:+.3f}, {r['lave_minus_vqa']['ci95'][1]:+.3f}]",
        f"Human 'right' rate (weighted to the pool): {f(r['human_right_rate_weighted'])}", "",
        f"**Decision (pre-declared rule): {r['decision']}**", ""])


def main(argv):
    marks = read_marks(argv[1]); key = list(csv.DictReader(open(argv[2])))
    out = Path(argv[3]); out.mkdir(parents=True, exist_ok=True)
    r = score(marks, key)
    (out / "H_report.json").write_text(json.dumps(r, indent=1)); md = report(r)
    (out / "H_report.md").write_text(md); print(md); print("H_EVAL_OK")


if __name__ == "__main__":
    main(sys.argv)
