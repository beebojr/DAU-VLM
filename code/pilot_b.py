"""Pilot B (offline, TRAIN only), read by docs/research_gap/PILOT_B_PLAN.md (sha e5fdd4b3603d3c7e).

  python code/pilot_b.py <out_dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k20_eval as K20E  # noqa: E402
from k06_vse_rep import labels as k06_labels  # noqa: E402
from k22_eval import _norm as vnorm  # noqa: E402
from cal_amb_eval import norm as hnorm  # noqa: E402

ROOT = HERE.parent
K21 = ROOT / "results" / "innovation" / "K21_outputs"
FIRST = ("clean", "blur", "occlude", "lowlight")


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def main(out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    rows20 = K20E.load(ROOT / "results" / "innovation" / "K20_outputs")[0]
    stored = {r["key"]: r["lab"] for r in rows20 if r["lab"] is not None}
    units = []
    for part in ("train_k20set", "train_new"):
        d = K21 / part
        jobs = {r["key"]: r for r in jl(d / "jobs.jsonl")}
        judge = {r["ckey"]: r for r in jl(d / "judge.jsonl")}
        refs = json.load(open(d / "items_refs.json"))["refs"]
        by = {}
        for c in jl(d / "cands.jsonl"):
            by.setdefault(c["key"], []).append(c)
        for key, cs in by.items():
            j = jobs.get(key)
            if j is None or j["version"] not in FIRST:
                continue
            rf = refs.get(key.rsplit("|", 1)[0])
            if not rf:
                continue
            labs = []
            for c in sorted(cs, key=lambda c: int(c["ci"])):
                if c["is_first"] and j.get("a0_given"):
                    lab = stored.get(key)
                else:
                    jr = judge.get(c["ckey"])
                    lab = k06_labels(c["text"], rf, jr["score"]) if jr is not None else None
                if lab is None:
                    labs = None; break
                labs.append((int(c["ci"]), c["text"], int(lab["error"]) == 1))
            if not labs:
                continue
            ans = [a for a in [vnorm(j.get("a0"))] + [vnorm(s) for s in j.get("samples", [])] if a]
            votes = [sum(a == vnorm(t) for a in ans) for _, t, _ in labs]
            order = sorted(range(len(labs)), key=lambda i: (-votes[i], labs[i][0]))
            top1 = order[0]; top2 = order[:2]
            hr = [hnorm(x) for x in rf]
            agree = max(hr.count(x) for x in set(hr)) / len(hr)
            units.append({"key": key, "type": j["version"], "agree": agree, "n_c": len(labs), "v1": votes[top1],
                          "top1_right": not labs[top1][2], "set_right": any(not labs[i][2] for i in top2),
                          "set_size": len(top2)})
    U = units
    n = len(U)

    def summ(sel):
        s = [u for u in U if sel(u)]
        if not s:
            return None
        a1 = 100 * np.mean([u["top1_right"] for u in s]); a2 = 100 * np.mean([u["set_right"] for u in s])
        return {"n": len(s), "top1_acc": a1, "top2_cov": a2, "gain": a2 - a1,
                "share_size2": 100 * np.mean([u["set_size"] == 2 for u in s])}
    amb = lambda u: u["agree"] <= 0.5  # noqa: E731
    clr = lambda u: u["agree"] >= 0.8  # noqa: E731
    rep = {"plan_sha": "e5fdd4b3603d3c7e", "n_units": n,
           "B1_overall": summ(lambda u: True), "B1_ambiguous": summ(amb), "B1_clearcut": summ(clr),
           "B1_by_type": {t: summ(lambda u, t=t: u["type"] == t) for t in FIRST},
           "B1_by_type_ambiguous": {t: summ(lambda u, t=t: u["type"] == t and amb(u)) for t in FIRST}}
    resc = [u for u in U if (not u["top1_right"]) and u["set_right"]]
    rep["B2_rescue_rate"] = 100 * len(resc) / n
    rep["B3_share_ambiguous_all"] = 100 * np.mean([amb(u) for u in U])
    rep["B3_share_ambiguous_rescued"] = 100 * np.mean([amb(u) for u in resc]) if resc else None
    rep["CB1"] = bool(rep["B1_overall"]["gain"] >= 8)
    rep["CB2"] = bool(rep["B1_ambiguous"]["gain"] >= 1.5 * rep["B1_clearcut"]["gain"])
    rep["CB3"] = bool(resc and rep["B3_share_ambiguous_rescued"] >= rep["B3_share_ambiguous_all"] + 10)
    # selective rule: set only when top-1 has <= 3 of 6 votes
    sel_set = [u for u in U if u["v1"] <= 3]
    cov_sel = np.mean([(u["set_right"] if u["v1"] <= 3 else u["top1_right"]) for u in U]) * 100
    rep["selective_rule"] = {"share_with_set": 100 * len(sel_set) / n, "coverage": cov_sel,
                             "gain_kept": cov_sel - rep["B1_overall"]["top1_acc"]}
    json.dump(rep, open(out / "pilot_b.json", "w"), indent=1, default=float)
    print(json.dumps(rep, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1])
