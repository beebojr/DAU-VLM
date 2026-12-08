"""Rebuild every number the thesis reports from the saved run files, and check each against its frozen report.

  python code/reproduce_all.py <out_dir>

What it does (CPU only, no model is loaded; about 5-10 minutes):
  1. VSE replication (K06 run 2, K06b run 1): k06_vse_rep.analyze() on the saved k06_rows.jsonl.
  2. Decision experiments D01-D04: run_decision.py's own loaders and procedures on the saved caches and run folders.
  3. ReCoVERR pooled on 300 items (R04 run 2 + R05 100 + R05 200): repro/scripts/r05_pool.py on the saved files.
  4. Hand-check of the LAVE judge: agreement between the 60 hand labels and the judge.
  5. K09 hard-image test: code/stress_eval.py on the three saved K09 runs (blur, occlude, lowlight).
Each recomputed report is compared field by field with the committed one (numbers to 1e-9, text exactly). Then
<out_dir>/THESIS_NUMBERS.md lists every headline number with its source file and whether it reproduced.
Exit code 0 and the line REPRODUCE_ALL_OK only if everything matches.
"""
from __future__ import annotations

import contextlib
import csv
import io
import json
import math
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

TOL = 1e-9

# Where every saved input lives (relative to the repo root).
K06_RUNS = {"K06": "notebooks/runs/K06_run2", "K06b": "notebooks/runs/K06b_run1"}
DEC = "results/decision"
K06B, K07, K08 = "notebooks/runs/K06b_run1", "results/decision/K07_outputs", "notebooks/runs/K08_run3"
R03, R04 = "repro/results/R03_L4", "repro/results/R04_run2"
R05 = "repro/results/R05"
HANDCHECK = "repro/results/R04_run2/handcheck_60_labelled.csv"
K09 = {c: f"notebooks/runs/K09_{c}" for c in ("blur", "occlude", "lowlight")}
STRESS = "results/stress"

# Plain-words guide written into THESIS_NUMBERS.md (static text; the numbers below it are rebuilt every run).
GUIDE = """
## What each notebook and document does (plain words)

Picture the whole project as a school. A **student** (the AI model) answers questions about photos. A **marker**
(the LAVE judge) gives marks. We give the student practice exams, keep every exam paper, and then test different
"skip the questions you are unsure about" strategies on the saved papers.

### Notebooks that run on Kaggle (they need the GPU, the "classroom")

| Name | What it does | Analogy |
|---|---|---|
| **K01 / K01_r2** | First practice exam: 500 questions, each answered many ways, all answers saved. K01_r2 fixed the student writing long sentences instead of short answers. | Photocopying every exam paper so we can mark them later at home. |
| **K01_r3 + K04** | Redo of the VSE method exactly as its paper describes (a fresh grainy picture for each answer), plus a "do these two answers mean the same?" check. | A referee who reads two answers and says "same meaning" or "different". |
| **K05** | Does grainy noise change the student's answers at all? It flips 37% of first answers but adds no extra variety when sampling. | Shaking the photo to see whether the student changes their mind. |
| **K06 / K06b** | The VSE replication on a bigger set (K06b: 545 questions, marked by the LAVE judge). Result: does not replicate (AUROC 0.742 vs 0.783). | Re-running someone else's experiment and getting a slightly different result. |
| **K07** | Collects the extra clues for the 7B student: how confident its words were, its own "am I right?" check, and 10 retry answers. | Asking "are you sure?" and noting how hesitant the voice sounded. |
| **K08** | Same as K07 for the smaller 3B student. | A second, weaker student sitting the same exam. |
| **R01-R05** | Run ReCoVERR (the evidence-gathering method) in batches of 100 questions; pooled to 300. Result: replicates. | Running the same recipe three times and averaging the batches. |
| **K09 (blur / occlude / lowlight)** | Same 273 test questions, but every photo is blurred, half-covered by a grey square, or made very dark. | Sitting the exam with smudged, torn or dim papers. |
| **K10** | CPU only. Draws real example photos for each outcome of our rule (answered right, answered wrong, abstained...). | A teacher laying out marked papers on a table to see the pattern in mistakes. |

### Computer-only steps (no GPU, they re-use the saved answers)

| Name | What it does | Analogy |
|---|---|---|
| **D01-D04** | Replays the saved exam papers under different rules (always answer; answer or skip; answer, retry or skip). D01 pilot, D02 7B main test, D03 3B, D04 3B first then 7B. | Trying different exam strategies on past papers to see which scores best. |
| **stress_eval.py** | Reads the K09 results by the rules we fixed in advance and writes the verdicts. | A referee applying the rulebook that was sealed before the match. |
| **reproduce_all.py** | Rebuilds every number in this file from the saved results and checks it against the reports. | An auditor who re-adds every figure from the receipts. |
| **Hand-check (60 answers)** | You marked 60 answers yourself; we compared with the judge (45/60 agree). | Checking the marker's marking against your own. |

### Documents

| Name | What it does | Analogy |
|---|---|---|
| **Pre-declaration files** (decision pilot, K05, K06, K09) | Rules for success written before any run. | A sealed envelope opened after the match. |
| **Research_Notes_Journal.md** | Day-by-day record of what we did and why. | The lab diary. |
| **Thesis_Handbook_Defense_Guide.md** | One-stop reference: the papers, our system, the numbers, likely questions. | The revision guide before the viva. |
| **docs/learn (parts 00-14)** | A step-by-step course to understand every idea. | The textbook. |
| **THESIS_NUMBERS.md (this file)** | Every headline number next to the file it comes from. | The scoreboard with receipts. |

## How to read the two pictures

**K09_risk_coverage.png (the line chart).** Left to right = how many questions the system answers (it answers the
most certain ones first). Up = how many of the answers it gave are wrong. A lower line is better. The right-hand end of
each line is "always answer", so it shows each condition's plain error rate: clean 0.25, blur 0.51, occlude 0.30,
lowlight 0.27. The dotted line is our 20% wrong-answer target. The blue (blur) line sits far above the others: at the
same number of answers, many more are wrong. By eye, staying under the 20% line needs about 85% of questions
answered on clean pictures, but only about 18% on blurred ones. The cutoff we learned on clean pictures lets through
too many wrong answers under blur (42% answered, 32% wrong).

**K10_answered_wrong.png (the photo page).** Every tile is a question the system chose to answer and the judge marked
wrong (36 of 273; 12 shown). Under each photo: the question, "a0" (the model's answer), "refs" (what the 10 human
annotators wrote, with x-counts), and U (the uncertainty score; lower = more certain; all are below the answer cutoff
0.411, which is why it answered). My reading of the 12 (not a measured rate): 4 clearly look right (e.g. "Hole" for the
middle of a doughnut, where 5 humans wrote "hole"), 4 are borderline, and 4 are really wrong (e.g. "Window" when
humans say "laptop"). That fits the hand-check: the judge is stricter than a person.
"""


# ----------------------------------------------------------------------------- comparison
def _num(x):
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    if x in ("inf", "-inf"):
        return float(x)
    return None


def compare(new, old, path="", skip=("meta",)):
    """Differences between two JSON-like objects: numbers within TOL (NaN equals NaN), everything else exactly."""
    out = []
    a, b = _num(new), _num(old)
    if a is not None and b is not None:
        if math.isnan(a) and math.isnan(b):
            return out
        if math.isinf(a) or math.isinf(b):
            return out if a == b else [f"{path}: {new} != {old}"]
        return out if abs(a - b) <= TOL * max(1.0, abs(b)) else [f"{path}: {new!r} != {old!r}"]
    if isinstance(new, dict) and isinstance(old, dict):
        for k in sorted(set(new) | set(old)):
            if k in skip:
                continue
            if k not in new or k not in old:
                out.append(f"{path}/{k}: only in {'new' if k in new else 'frozen'}")
            else:
                out += compare(new[k], old[k], f"{path}/{k}", skip)
        return out
    if isinstance(new, (list, tuple)) and isinstance(old, (list, tuple)):
        if len(new) != len(old):
            return [f"{path}: length {len(new)} != {len(old)}"]
        for i, (x, y) in enumerate(zip(new, old)):
            out += compare(x, y, f"{path}[{i}]", skip)
        return out
    return out if new == old else [f"{path}: {new!r} != {old!r}"]


def _json(p):
    return json.loads(Path(p).read_text())


def _quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


# ----------------------------------------------------------------------------- 1. VSE replication
def vse(out):
    import k06_vse_rep as K
    res = {}
    for tag, d in K06_RUNS.items():
        d = ROOT / d
        frozen = _json(d / "k06_report.json")
        rows = [json.loads(l) for l in open(d / "k06_rows.jsonl")]
        new = _quiet(K.analyze, rows, frozen.get("meta"), out / tag)
        res[tag] = {"new": new, "diff": compare(new, frozen), "source": str(d.relative_to(ROOT) / "k06_report.json")}
    return res


# ----------------------------------------------------------------------------- 2. decision experiments
def decision(out):
    import run_decision as R
    jobs = {"D01": ["d01", str(out / "D01")],
            "D02": ["d02", str(out / "D02"), str(ROOT / K06B), str(ROOT / K07)],
            "D03": ["d02", str(out / "D03"), str(ROOT / K08), str(ROOT / K08), "--tag", "D03"],
            "D04": ["d04", str(out / "D04"), str(ROOT / K08), str(ROOT / K06B)]}
    res = {}
    for tag, argv in jobs.items():
        _quiet(R.main, argv)
        new, frozen = _json(out / tag / f"{tag}_report.json"), _json(ROOT / DEC / tag / f"{tag}_report.json")
        diff = compare(new, frozen)
        ex_new = (out / tag / f"{tag}_examples.csv").read_text(encoding="utf-8")
        ex_old = (ROOT / DEC / tag / f"{tag}_examples.csv").read_text(encoding="utf-8")
        if ex_new != ex_old:
            diff.append(f"{tag}_examples.csv differs")
        res[tag] = {"new": new, "diff": diff, "source": f"{DEC}/{tag}/{tag}_report.json"}
    return res


# ----------------------------------------------------------------------------- 5. K09 hard images
def stress(out):
    import stress_eval as S
    out.mkdir(parents=True, exist_ok=True)
    argv = [str(out), str(ROOT / K06B), str(ROOT / K07)] + [f"{c}={ROOT / d}" for c, d in K09.items()]
    _quiet(S.main, argv)
    new, frozen = _json(out / "K09_report.json"), _json(ROOT / STRESS / "K09_report.json")
    return {"new": new, "diff": compare(new, frozen), "source": f"{STRESS}/K09_report.json"}


# ----------------------------------------------------------------------------- 3. ReCoVERR pooled
def recoverr(out):
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        parts = []
        for name in ("R05_100_results.zip", "R05_200_results.zip"):
            d = Path(tmp) / name[:-4]
            with zipfile.ZipFile(ROOT / R05 / name) as z:
                z.extractall(d)
            parts.append(str(d))
        cmd = [sys.executable, str(ROOT / "repro/scripts/r05_pool.py"), str(ROOT / R04 / "calibrator_blip2flant5xl_aokvqa_own.pkl"),
               str(out / "R05_pooled"), "--r04", str(ROOT / R03), str(ROOT / R04), *parts]
        p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        return {"new": {}, "diff": [f"r05_pool.py failed: {p.stderr[-400:]}"], "source": f"{R05}/R05_pooled.json"}
    new, frozen = _json(out / "R05_pooled.json"), _json(ROOT / R05 / "R05_pooled.json")
    return {"new": new, "diff": compare(new, frozen), "source": f"{R05}/R05_pooled.json"}


# ----------------------------------------------------------------------------- 4. hand-check
def agreement(rows):
    """rows: (judge_score, human_label) pairs on the 0 / 0.5 / 1 scale."""
    n = len(rows)
    exact = sum(j == h for j, h in rows)
    bj = [j == 1 for j, _ in rows]; bh = [h == 1 for _, h in rows]
    po = sum(x == y for x, y in zip(bj, bh)) / n
    pj, ph = sum(bj) / n, sum(bh) / n
    pe = pj * ph + (1 - pj) * (1 - ph)
    z = 1.959963984540054                                     # Wilson 95% interval for the exact agreement
    p = exact / n; den = 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / den, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return {"n": n, "exact_agree": exact, "exact_rate": p, "exact_wilson95": [mid - half, mid + half],
            "binary_agree": round(po * n), "binary_rate": po, "kappa_binary": (po - pe) / (1 - pe) if pe < 1 else float("nan"),
            "judge_correct_rate": pj, "human_correct_rate": ph,
            "judge0_human1": sum(j < 1 and h == 1 for j, h in rows), "judge1_human_lt1": sum(j == 1 and h < 1 for j, h in rows)}


HANDCHECK_EXPECTED = {"n": 60, "exact_agree": 45, "binary_agree": 46, "judge0_human1": 12, "judge1_human_lt1": 2}


def handcheck():
    with open(ROOT / HANDCHECK, encoding="utf-8") as fh:
        rd = list(csv.DictReader(fh))
    lab = next(k for k in rd[0] if k.startswith("YOUR_LABEL"))
    rows = [(float(r["judge_score"]), float(r[lab])) for r in rd if r[lab].strip()]
    new = agreement(rows)
    diff = [f"/{k}: {new[k]} != {v}" for k, v in HANDCHECK_EXPECTED.items() if new[k] != v]
    if abs(new["kappa_binary"] - 0.52) > 0.005:
        diff.append(f"/kappa_binary: {new['kappa_binary']:.3f} != 0.52 (journal)")
    return {"new": new, "diff": diff, "source": HANDCHECK}


# ----------------------------------------------------------------------------- headline table
def _g(d, *keys):
    for k in keys:
        d = d[k]
    return d


def headline(res):
    """(experiment, quantity, value, source) for every number the email and the handbook quote."""
    L = []
    k6 = res["vse"]["K06b"]["new"]
    for c, name in (("se_base", "SE (clean)"), ("proto_base", "u_txt (clean)"), ("se_t", "SE +T (noise)"), ("vse", "VSE")):
        L.append(("VSE replication K06b (545 items, LAVE)", f"AUROC {name}", f"{k6['auroc'][c]:.3f}", res["vse"]["K06b"]["source"]))
    g = k6["paired"]["se_t_vs_se_base"]
    L.append(("VSE replication K06b", "noise gain SE +T - SE", f"{g['delta']:+.3f} [{g['ci95'][0]:+.3f}, {g['ci95'][1]:+.3f}]",
              res["vse"]["K06b"]["source"]))
    L.append(("VSE replication K06b", "verdict", k6["verdict"], res["vse"]["K06b"]["source"]))
    r5 = res["recoverr"]["new"]
    if r5:
        v = r5["verdict"]
        L.append(("ReCoVERR pooled (300 items, LAVE)", "coverage", f"{v['r1_coverage']:.3f}", res["recoverr"]["source"]))
        L.append(("ReCoVERR pooled", "risk [95% CI]", f"{v['r1_risk']:.3f} [{v['r1_risk_ci95'][0]:.3f}, {v['r1_risk_ci95'][1]:.3f}]",
                  res["recoverr"]["source"]))
        L.append(("ReCoVERR pooled", "verdict", v["result"], res["recoverr"]["source"]))
    for tag in ("D01", "D02", "D03", "D04"):
        ev = res["decision"][tag]["new"]["primary"]; src = res["decision"][tag]["source"]
        p = ev["policies"]
        L.append((tag, "error rate of a0 (all items)", f"{ev['error_rate']:.3f}", src))
        L.append((tag, "AUROC U vs best single (Part B)", f"{ev['D_H1']['auroc_U']:.3f} vs {ev['D_H1']['auroc_best_single']:.3f} "
                  f"({ev['D_H1']['delta']:+.3f} [{ev['D_H1']['ci95'][0]:+.3f}, {ev['D_H1']['ci95'][1]:+.3f}])", src))
        for pol in ("P0_always_answer", "P2_U_one_cutoff", "P3_three_way"):
            m = p[pol]
            L.append((tag, f"{pol}: coverage / risk / Phi_1", f"{m['coverage']:.3f} / "
                      f"{'-' if m['risk'] is None else format(m['risk'], '.3f')} / {m['phi1']:+.3f}", src))
        h = ev["D_H2b"]
        L.append((tag, "D-H2b three-way vs same coverage a0 only", f"{h['delta']:+.3f} [{h['ci95'][0]:+.3f}, {h['ci95'][1]:+.3f}] "
                  f"-> {h['verdict']}", src))
        h3 = ev["D_H3"]
        L.append((tag, "D-H3 try again: wrong->right / right->wrong", f"{h3['wrong_to_right']} / {h3['right_to_wrong']} "
                  f"(p = {h3['mcnemar_p']:.3f})", src))
    ref = res["decision"]["D04"]["new"]["reference"]
    L.append(("D04", "7B always answer Phi_1 (Part B)", f"{ref['7B_always_answer_partB']['phi1']:+.3f}", res["decision"]["D04"]["source"]))
    hc = res["handcheck"]["new"]
    L.append(("LAVE hand-check (60 R04 answers, 1 rater)", "agreement exact / binary / kappa",
              f"{hc['exact_agree']}/{hc['n']} / {hc['binary_agree']}/{hc['n']} / {hc['kappa_binary']:.2f}", res["handcheck"]["source"]))
    L.append(("LAVE hand-check", "judge correct vs human correct", f"{hc['judge_correct_rate']:.3f} vs {hc['human_correct_rate']:.3f}",
              res["handcheck"]["source"]))
    st = res["stress"]["new"]["conditions"]; src = res["stress"]["source"]
    for c, v in st.items():
        h0, h1, h2, h3 = v["S_H0"], v["S_H1"], v["S_H2"], v["S_H3"]
        L.append((f"K09 {c} (273 Part-B items, 7B)", "S-H0 error clean -> hard",
                  f"{h0['error_clean']:.3f} -> {h0['error_hard']:.3f} [{h0['ci95'][0]:+.3f}, {h0['ci95'][1]:+.3f}] {h0['verdict']}", src))
        L.append((f"K09 {c}", "S-H1 AUROC U hard (clean)",
                  f"{h1['auroc_U']:.3f} [{h1['ci95'][0]:.3f}, {h1['ci95'][1]:.3f}] ({h1['auroc_U_clean']:.3f}) {h1['verdict']}", src))
        L.append((f"K09 {c}", "S-H2 P2 risk / coverage",
                  f"{h2['risk']:.3f} [{h2['risk_ci95'][0]:.3f}, {h2['risk_ci95'][1]:.3f}] / {h2['coverage_hard']:.3f} {h2['verdict']}", src))
        L.append((f"K09 {c}", "S-H3 abstain gain hard - clean",
                  f"{h3['delta']:+.3f} [{h3['ci95'][0]:+.3f}, {h3['ci95'][1]:+.3f}] {h3['verdict']}", src))
    return L


def main(argv):
    out = Path(argv[0]).resolve(); out.mkdir(parents=True, exist_ok=True)
    res = {"vse": vse(out / "vse"), "decision": decision(out / "decision"), "recoverr": recoverr(out / "recoverr"),
           "handcheck": handcheck(), "stress": stress(out / "stress")}
    checks = []
    for name, part in (("VSE K06", res["vse"]["K06"]), ("VSE K06b", res["vse"]["K06b"]),
                       *[(t, res["decision"][t]) for t in ("D01", "D02", "D03", "D04")],
                       ("ReCoVERR pooled", res["recoverr"]), ("Hand-check", res["handcheck"]),
                       ("K09 hard images", res["stress"])):
        checks.append((name, part["source"], part["diff"]))
    ok = all(not d for _, _, d in checks)
    md = ["# Thesis numbers, rebuilt from the saved files", "",
          f"Generated by `code/reproduce_all.py`. Overall: **{'all reproduced' if ok else 'MISMATCHES, see below'}**.", "",
          "## Checks (recomputed report vs committed report)", "", "| Part | Frozen report | Result |", "|---|---|---|"]
    md[4:4] = GUIDE.strip("\n").splitlines() + [""]
    for name, src, d in checks:
        md.append(f"| {name} | `{src}` | {'reproduced exactly' if not d else f'{len(d)} differences'} |")
    md += ["", "## Headline numbers", "", "| Experiment | Quantity | Value | Source |", "|---|---|---|---|"]
    md += [f"| {e} | {q} | {v} | `{s}` |" for e, q, v, s in headline(res)]
    bad = [(n, d) for n, _, d in checks if d]
    if bad:
        md += ["", "## Differences", ""]
        for n, d in bad:
            md += [f"- **{n}**: " + "; ".join(d[:10]) + (" …" if len(d) > 10 else "")]
    (out / "THESIS_NUMBERS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print("REPRODUCE_ALL_OK" if ok else "REPRODUCE_ALL_MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
