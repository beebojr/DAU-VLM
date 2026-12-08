"""K20 descriptive companion (post hoc, not a test): per-question decisions of the final DAU-VLM on the 273 Part B
questions, for the example slides and the one-page results table.

Uses k20_eval's own fit (same seed, same data), so S, t and the photo flag are exactly those behind K20_report.
Writes K20_cases.csv (one row per question x first-photo condition) and K20_cases_summary.json (per-condition Wilson
intervals of the error rate, outcome counts, outcomes of the asked questions).
Run: python code/k20_cases.py results/innovation/K20_report results/innovation/K20_outputs
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k20_eval as E  # noqa: E402


def cases(k20_dir):
    rows, hid, img = E.load(k20_dir)
    tr = E.arrays(rows, hid, img, lambda r: r["split"] in ("fresh", "partA"))
    te = E.arrays(rows, hid, img, lambda r: r["split"] == "partB")
    fit = E.fit_dauvlm(tr)
    pc = E.fit_photo_check(rows, img)
    S = E.score(fit, te)
    flag = pc["model"].decision_function(te["IMG"]) > pc["tau"]
    items, dec = E.decide(te, S, fit["t"], flag)
    idx = {(i, v): k for k, (i, v) in enumerate(zip(te["item"].tolist(), te["version"]))}
    a0 = {r["key"]: r.get("a0") for r in rows}
    out = []
    for c in E.FIRST:
        for j, i in enumerate(items):
            f, n = idx[(i, c)], idx[(i, E.NEW[c])]
            out.append({"item": i, "condition": c, "a0_first": a0[te["key"][f]], "wrong_first": int(te["wrong"][f]),
                        "S_first": round(float(S[f]), 4), "flag_first": int(flag[f]),
                        "a0_new": a0[te["key"][n]], "wrong_new": int(te["wrong"][n]), "S_new": round(float(S[n]), 4),
                        **{f"{p}_outcome": dec[c][p]["outcome"][j] for p in ("plain", "aoa", "dau", "cf")},
                        "dau_request": int(dec[c]["dau"]["request"][j]), "cf_request": int(dec[c]["cf"]["request"][j])})
    return out, fit["t"]


def summary(out, t):
    s = {"t": t, "per_condition": {}}
    for c in E.FIRST:
        r = [x for x in out if x["condition"] == c]
        for p in ("plain", "aoa", "dau", "cf"):
            o = [x[f"{p}_outcome"] for x in r]
            k, n = sum(v == "wrong" for v in o), sum(v != "none" for v in o)
            w = E.E19.QL.wilson(k, n) if n else (None, None)
            s["per_condition"].setdefault(c, {})[p] = {
                "n": len(r), "right_first": sum(v == "right_first" for v in o), "right_new": sum(v == "right_new" for v in o),
                "wrong": k, "none": sum(v == "none" for v in o), "answered": n,
                "requests": sum(x[f"{p}_request"] for x in r) if p in ("dau", "cf") else 0,
                "error_rate": 100 * k / n if n else None,
                "wilson95": [100 * w[0], 100 * w[1]] if n else None}
        asked = [x for x in r if x["dau_request"]]
        s["per_condition"][c]["dau_asked_outcomes"] = {v: sum(x["dau_outcome"] == v for x in asked)
                                                      for v in ("right_new", "wrong", "none")}
        s["per_condition"][c]["first_wrong_then"] = {v: sum(x["dau_outcome"] == v for x in r if x["wrong_first"])
                                                     for v in ("right_first", "right_new", "wrong", "none")}
    return s


def main(argv):
    out_dir, k20_dir = Path(argv[1]), Path(argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, t = cases(k20_dir)
    with open(out_dir / "K20_cases.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    s = summary(rows, t)
    json.dump(E.E19._jsonable(s), open(out_dir / "K20_cases_summary.json", "w"), indent=1)
    print(json.dumps(E.E19._jsonable(s), indent=1))


if __name__ == "__main__":
    main(sys.argv)
