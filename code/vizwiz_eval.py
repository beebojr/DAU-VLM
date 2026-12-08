"""K16: the frozen decision rule on real photos (VizWiz-VQA), read by docs/K16_VIZWIZ_PREDECLARATION.md.

  python code/vizwiz_eval.py <out_dir> <K16_vizwiz_outputs>

Nothing is fitted: U, t (frozen_policies.json) and the detector D1 (frozen_detector.json) come from A-OKVQA; the
answerability threshold is 0.5.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c_eval as C  # noqa: E402  (auroc)
import decision_policy as D  # noqa: E402
import ece_eval as EC  # noqa: E402
import freeze_detector as FD  # noqa: E402
import innov_eval3 as E3  # noqa: E402
import innov_eval4 as E4  # noqa: E402
import k14_eval as K  # noqa: E402  (holm, detector path)
import quality_v2 as Q  # noqa: E402
import run_decision as R  # noqa: E402

SIG = ("s1_wordconf", "s2_selfcheck", "s3_se_clean", "s4_vse_noisy")
Q_T = 0.5
CATS = ("yes/no", "number", "other", "unanswerable")


def _risk(o):
    o = np.asarray(o); a = o != 0
    return float((o[a] == -1).mean()) if a.any() else np.nan


def three_way(U, t, cause):
    """0 answer, 1 ask for a new photo, 2 abstain."""
    U = np.asarray(U); cause = np.asarray(cause, bool)
    return np.where(U <= t, 0, np.where(cause, 1, 2))


def action_table(act, unans, right):
    unans = np.asarray(unans, bool); right = np.asarray(right, bool); act = np.asarray(act)
    names = ("answer", "request", "abstain"); tab = {}
    for truth, m in (("answerable", ~unans), ("unanswerable", unans)):
        tab[truth] = {nm: int(((act == k) & m).sum()) for k, nm in enumerate(names)}
    rq = act == 1
    return {"table": tab,
            "request_precision": float(unans[rq].mean()) if rq.any() else None,
            "request_recall": float(rq[unans].mean()) if unans.any() else None,
            "wrong_answers_to_unanswerable": int(((act == 0) & unans & ~right).sum()),
            "answered_unanswerable": int(((act == 0) & unans).sum()),
            "needless_requests_answerable": int((rq & ~unans).sum())}


def evaluate(d, t, b=D.B):
    """d: dict of arrays over the same questions: U, s1..s4, q, right, unans, f1, category."""
    n = len(d["U"]); wrong = ~np.asarray(d["right"], bool); unans = np.asarray(d["unans"], bool)
    sh = np.where(d["right"], 1, -1); p2 = np.where(d["U"] <= t, sh, 0)
    idx = D._boot_idx(n, b); full = np.arange(n); T = {}

    def boot(f):
        v = np.array([f(k) for k in idx], float); v = v[~np.isnan(v)]
        return v, [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    def au(s, y, k):
        a = C.auroc(np.asarray(s)[k], np.asarray(y)[k]); return np.nan if a is None else a

    tests = {"V-H1": (lambda k: au(d["U"], wrong, k) - au(d["s1_wordconf"], wrong, k)),
             "V-H2": (lambda k: _risk(sh[k]) - _risk(p2[k])),
             "V-H3": (lambda k: au(1 - d["q"], unans, k) - au(d["U"], unans, k))}
    for h, f in tests.items():
        dd = f(full); v, ci = boot(f)
        T[h] = {"delta": float(dd), "ci95": ci, "p_one_sided": float((v <= 0).mean()),
                "verdict": "supported" if ci[0] > 0 else "directional" if dd > 0 else "not supported"}
    T["V-H1"].update(auroc_U=au(d["U"], wrong, full), auroc_s1=au(d["s1_wordconf"], wrong, full))
    T["V-H2"].update(risk_P0=_risk(sh), risk_P2=_risk(p2))
    T["V-H3"].update(auroc_1mq=au(1 - d["q"], unans, full), auroc_U=au(d["U"], unans, full))
    T["holm"] = K.holm({h: T[h]["p_one_sided"] for h in tests})
    ok = lambda h: T[h]["verdict"] == "supported"  # noqa: E731
    overall = ("the decision rule transfers to real photos" if ok("V-H1") and ok("V-H2") else
               "the rule lowers the wrong share on real photos, but U is not shown better than raw confidence"
               if ok("V-H2") else "the rule does not transfer to real photos without refitting")
    overall += ("; the answerability signal is the better cause signal on real photos" if ok("V-H3") else
                "; the answerability signal is not shown better than U at finding unanswerable photos")
    res = {"n": n, "t": t, "tests": T, "overall": overall}
    res["decision"] = {p: {"coverage": float((o != 0).mean()), "risk": _risk(o), "phi1": float(np.mean(o)),
                           "right_per_100": 100 * float((o == 1).mean())} for p, o in (("P0", sh), ("P2", p2))}
    sigs = {"U": d["U"], **{k: d[k] for k in SIG}, "1-q": 1 - d["q"]}
    res["auroc"] = {"wrong": {k: C.auroc(v, wrong) for k, v in sigs.items()},
                    "unanswerable": {k: C.auroc(v, unans) for k, v in sigs.items()}}
    res["three_way"] = {"3W-q": action_table(three_way(d["U"], t, d["q"] < Q_T), unans, d["right"]),
                        "3W-D1": action_table(three_way(d["U"], t, d["f1"]), unans, d["right"])}
    bt = np.array([EC.ece(d["U"][k], wrong[k]) for k in idx])
    res["ece_U"] = {"ece10": EC.ece(d["U"], wrong), "ci95": [float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))],
                    "mean_U": float(np.mean(d["U"])), "error_rate": float(wrong.mean())}
    cat = np.asarray(d["category"]); res["by_category"] = {}
    for c in CATS:
        m = cat == c
        if m.any():
            res["by_category"][c] = {"n": int(m.sum()), "error_rate": float(wrong[m].mean()),
                                     "P2_coverage": float((p2[m] != 0).mean()), "P2_risk": _risk(p2[m]),
                                     "mean_q": float(np.mean(d["q"][m])), "mean_U": float(np.mean(d["U"][m]))}
    res["flags_D1"] = int(np.sum(d["f1"])); res["q_missing"] = int(d.get("q_missing", 0))
    return res


def load(run_dir):
    run_dir = Path(run_dir)
    s, ra, _, _, items = R.load_d02(run_dir, run_dir, "lave")
    fz = E4.frozen()
    U = E3.apply_lr(fz["U"], np.column_stack([s[k] for k in fz["signals_full"]]).astype(float))
    qv = {int(r["item"]): r["q"] for r in csv.DictReader(open(run_dir / "k16_answerability.csv"))}
    lab = {int(r["item"]): r for r in csv.DictReader(open(run_dir / "k16_labels.csv"))}
    qual = {int(r["item"]): [float(r[k]) for k in Q.FEATURES] for r in csv.DictReader(open(run_dir / "k16_quality.csv"))}
    assert sorted(qv) == sorted(lab) == sorted(qual) == list(items), "K16 files cover different questions"
    raw = [qv[i] for i in items]
    q = np.array([0.5 if v in ("", "None", None) else float(v) for v in raw])
    d1 = json.loads(K.D1_PATH.read_text())
    d = {"U": U, **{k: np.asarray(s[k], float) for k in SIG}, "q": q, "right": np.asarray(ra, bool),
         "unans": np.array([lab[i]["category"] == "unanswerable" for i in items]),
         "category": [lab[i]["category"] for i in items],
         "f1": FD.predict(d1, np.array([qual[i] for i in items])) != "clean",
         "q_missing": sum(v in ("", "None", None) for v in raw)}
    return d, fz["t_answer"]


def report(r):
    T = r["tests"]; ci = lambda v, nd=3: f"[{v[0]:+.{nd}f}, {v[1]:+.{nd}f}]"  # noqa: E731
    hz = lambda h: "rejected" if T["holm"][h] else "not rejected"  # noqa: E731
    f3 = lambda x: "–" if x is None or x != x else f"{x:.3f}"  # noqa: E731
    L = ["# K16: the decision rule on real photos (VizWiz-VQA)", "",
         f"Rules: `docs/K16_VIZWIZ_PREDECLARATION.md`. {r['n']} VizWiz val questions; U, t = {r['t']:.4f} and D1 frozen "
         f"from A-OKVQA; nothing fitted on VizWiz. Missing q: {r['q_missing']}.", "",
         "## Pre-declared readings", "",
         f"- **V-H1** AUROC for a wrong answer, U {f3(T['V-H1']['auroc_U'])} − word confidence {f3(T['V-H1']['auroc_s1'])} = "
         f"{T['V-H1']['delta']:+.3f} {ci(T['V-H1']['ci95'])} → **{T['V-H1']['verdict']}** (Holm: {hz('V-H1')})",
         f"- **V-H2** risk always-answer {f3(T['V-H2']['risk_P0'])} − accept-or-abstain {f3(T['V-H2']['risk_P2'])} = "
         f"{T['V-H2']['delta']:+.3f} {ci(T['V-H2']['ci95'])} → **{T['V-H2']['verdict']}** (Holm: {hz('V-H2')})",
         f"- **V-H3** AUROC for 'unanswerable', 1 − q {f3(T['V-H3']['auroc_1mq'])} − U {f3(T['V-H3']['auroc_U'])} = "
         f"{T['V-H3']['delta']:+.3f} {ci(T['V-H3']['ci95'])} → **{T['V-H3']['verdict']}** (Holm: {hz('V-H3')})",
         f"- **Overall:** {r['overall']}", "", "## Decision (descriptive)", "",
         "| Policy | coverage | risk | right per 100 | Φ₁ |", "|---|---|---|---|---|"]
    for p, m in r["decision"].items():
        L.append(f"| {p} | {m['coverage']:.3f} | {f3(m['risk'])} | {m['right_per_100']:.1f} | {m['phi1']:+.3f} |")
    L += ["", "## AUROC of each signal", "", "| Signal | for a wrong answer | for 'unanswerable' |", "|---|---|---|"]
    for k in r["auroc"]["wrong"]:
        L.append(f"| {k} | {f3(r['auroc']['wrong'][k])} | {f3(r['auroc']['unanswerable'][k])} |")
    L += ["", "## Three-way decision: answer / ask for a new photo / abstain (descriptive; no retake exists in VizWiz)", ""]
    for nm, a in r["three_way"].items():
        tb = a["table"]
        L += [f"**{nm}** — request precision {f3(a['request_precision'])}, recall {f3(a['request_recall'])}; "
              f"wrong answers given to unanswerable questions {a['wrong_answers_to_unanswerable']}; needless requests on "
              f"answerable questions {a['needless_requests_answerable']}.", "",
              "| Truth | answer | request | abstain |", "|---|---|---|---|"]
        for tr, row in tb.items():
            L.append(f"| {tr} | {row['answer']} | {row['request']} | {row['abstain']} |")
        L.append("")
    e = r["ece_U"]
    L += [f"Calibration of U on VizWiz: ECE {e['ece10']:.3f} [{e['ci95'][0]:.3f}, {e['ci95'][1]:.3f}]; mean U "
          f"{e['mean_U']:.3f} vs error rate {e['error_rate']:.3f}. D1 flags {r['flags_D1']} of {r['n']} photos.", "",
          "## By VizWiz category", "", "| Category | n | error rate | P2 coverage | P2 risk | mean q | mean U |",
          "|---|---|---|---|---|---|---|"]
    for c, m in r["by_category"].items():
        L.append(f"| {c} | {m['n']} | {m['error_rate']:.3f} | {m['P2_coverage']:.3f} | {f3(m['P2_risk'])} | "
                 f"{m['mean_q']:.3f} | {m['mean_U']:.3f} |")
    return "\n".join(L) + "\n"


def main(argv):
    out = Path(argv[1]); out.mkdir(parents=True, exist_ok=True)
    d, t = load(argv[2]); r = evaluate(d, t)
    (out / "K16_report.json").write_text(json.dumps(r, indent=1, default=float))
    md = report(r); (out / "K16_report.md").write_text(md); print(md); print("K16_EVAL_OK")


if __name__ == "__main__":
    main(sys.argv)
