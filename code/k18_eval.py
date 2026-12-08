"""K18: fresh confirmatory test of the real-photo rules (part F) and the VQA-accuracy label check (part S).
Read by docs/K18_FRESH_CONFIRM_PREDECLARATION.md.

  python code/k18_eval.py s-g2 <out_dir> <K16_outputs> <K17_outputs> <G2_report.json>
  python code/k18_eval.py f    <out_dir> <K16_outputs> <K17_outputs> <K18_outputs>

Rules are fitted on K16 + K17 (g2_eval.fit, unchanged) and applied once to K18.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import decision_policy as D  # noqa: E402
import g2_eval as G  # noqa: E402
import innov_eval as IE  # noqa: E402
import k14_eval as K  # noqa: E402
import run_decision as R  # noqa: E402
import vizwiz_eval as VZ  # noqa: E402

ALPHA = IE.ALPHA
RULES = G.RULES


# ----------------------------------------------------------------------------- data
def load(run_dir, labels="lave"):
    d, t = VZ.load(run_dir)
    if labels == "vqa":
        _, ra, _, _, items = R.load_d02(run_dir, run_dir, "vqa")
        d = dict(d); d["right"] = np.asarray(ra, bool)
    return d, t


def concat(*ds):
    out = {}
    for k in ds[0]:
        if k == "q_missing":
            out[k] = sum(int(d.get(k, 0)) for d in ds)
        elif k == "category":
            out[k] = [c for d in ds for c in d[k]]
        else:
            out[k] = np.concatenate([np.asarray(d[k]) for d in ds])
    return out


def kappa(a, b):
    a = np.asarray(a, bool); b = np.asarray(b, bool); po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return {"agree": po, "kappa": (po - pe) / (1 - pe) if pe < 1 else None, "n": int(len(a)),
            "right_lave": float(a.mean()), "right_vqa": float(b.mean())}


def _norm(v):
    return "kept" if v in ("kept", "kept (point only)") else v


# ----------------------------------------------------------------------------- part F
def uv_scores(d, f):
    if f["uv_model"] is None:
        return np.full(len(d["U"]), np.inf)
    return f["uv_model"].predict_proba(np.column_stack([d[k] for k in G.SIG]).astype(float))[:, 1]


def three_way_uv(d, f):
    return VZ.three_way(uv_scores(d, f), f["t_v"], np.asarray(d["q"]) < G.GATE)


def guarantee_uv(cal, test, f, b=G.GUARANTEE_B, seed=G.GUARANTEE_SEED):
    """t_U refit on resampled U; t_v refit on resampled out-of-fold U_v scores (model held fixed)."""
    w = G._wrong(cal); X = np.column_stack([cal[k] for k in G.SIG]).astype(float)
    oof = D.oof_scores(X, w.astype(int), D.SPLIT_SEED)
    U = np.asarray(cal["U"]); Ut = np.asarray(test["U"]); Uvt = uv_scores(test, f)
    sh = np.where(test["right"], 1, -1); rng = np.random.default_rng(seed); n = len(U)
    res = {k: {"kept": 0, "none": 0, "risks": []} for k in ("P2-cal", "Uv-cal")}
    for _ in range(b):
        k = rng.integers(0, n, n)
        for name, t, s in (("P2-cal", IE.ltt_cutoff(U[k], w[k]), Ut), ("Uv-cal", IE.ltt_cutoff(oof[k], w[k]), Uvt)):
            if not np.isfinite(t):
                res[name]["none"] += 1; res[name]["kept"] += 1; continue
            r = G._risk(np.where(s <= t, sh, 0))
            res[name]["kept"] += int(np.isnan(r) or r <= ALPHA + 1e-12)
            if not np.isnan(r):
                res[name]["risks"].append(r)
    out = {}
    for name, v in res.items():
        cert = b - v["none"]
        out[name] = {"share_kept": v["kept"] / b, "none_certified": v["none"], "b": b,
                     "share_kept_certified": (v["kept"] - v["none"]) / cert if cert else None,
                     "median_test_risk": float(np.median(v["risks"])) if v["risks"] else None}
    return out


def evaluate_f(cal, test, t_frozen, b=D.B, gb=G.GUARANTEE_B):
    f = G.fit(cal, t_frozen)
    At, Ac = G.answers(test, f), G.answers(cal, f)
    Ot = {r: G.outcome(test, At[r]) for r in RULES}
    n = len(test["U"]); idx = D._boot_idx(n, b); T = {}
    unans = np.asarray(test["unans"], bool); act = three_way_uv(test, f); req = act == 1

    def boot(fn):
        v = np.array([fn(k) for k in idx], float); v = v[~np.isnan(v)]
        return v, ([float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [None, None])

    if not np.isfinite(f["t_v"]):
        T["F-H1"] = {"risk": None, "ci95": [None, None], "verdict": "not certified"}
    else:
        o = Ot["Uv-cal"]; r = G._risk(o); _, ci = boot(lambda k: G._risk(o[k]))
        T["F-H1"] = {"risk": r, "ci95": ci,
                     "verdict": ("kept" if ci[1] is not None and ci[1] <= ALPHA + 1e-12 else
                                 "kept (point only)" if r <= ALPHA + 1e-12 else "broken")}
    av, a2 = At["Uv-cal"], At["P2-cal"]

    def prec_gap(k):
        rq = req[k]
        return float(unans[k][rq].mean() - unans[k].mean()) if rq.any() else np.nan

    fam = {"F-H2": lambda k: float(av[k].mean() - a2[k].mean()), "F-H3": prec_gap}
    full = np.arange(n)
    for h, fn in fam.items():
        dd = fn(full); v, ci = boot(fn)
        T[h] = {"delta": float(dd) if not np.isnan(dd) else None, "ci95": ci,
                "p_one_sided": float((v <= 0).mean()) if len(v) else 1.0,
                "verdict": ("supported" if ci[0] is not None and ci[0] > 0 else
                            "directional" if dd is not None and not np.isnan(dd) and dd > 0 else "not supported")}
    T["F-H3"].update(request_precision=float(unans[req].mean()) if req.any() else None,
                     unanswerable_share=float(unans.mean()))
    T["holm"] = K.holm({h: T[h]["p_one_sided"] for h in fam})
    ok = lambda h: T[h]["verdict"] == "supported"  # noqa: E731
    overall = [("with 1,090 labelled real photos, a refit-and-certify rule keeps the 0.20 promise on unseen real photos"
                if _norm(T["F-H1"]["verdict"]) == "kept" else
                "the refit-and-certify rule does not keep the 0.20 promise on unseen real photos"),
               "refitting on real photos buys coverage" if ok("F-H2") else "refitting is not shown to buy coverage",
               "requests target unanswerable photos" if ok("F-H3") else "requests are not shown to target unanswerable photos"]
    res = {"n_cal": len(cal["U"]), "n_test": n, "alpha": ALPHA, "delta": IE.DELTA,
           "cutoffs": {k: (float(v) if np.isfinite(v) else None) for k, v in f.items() if k.startswith("t_")},
           "tests": T, "overall": overall,
           "test": {r: G.summary(Ot[r]) for r in RULES},
           "calibration": {r: G.summary(G.outcome(cal, Ac[r])) for r in RULES},
           "guarantee_check": guarantee_uv(cal, test, f, gb),
           "three_way_uv": VZ.action_table(act, unans, test["right"])}
    cat = np.asarray(test["category"]); res["by_category"] = {}
    for c in VZ.CATS:
        m = cat == c
        if m.any():
            res["by_category"][c] = {"n": int(m.sum()), **{r: G.summary(Ot[r][m]) for r in ("P2-frozen", "P2-cal", "Uv-cal")}}
    res["sanity"] = {nm: {"error_rate": float(G._wrong(d).mean()), "unanswerable": float(np.mean(d["unans"])),
                          "mean_U": float(np.mean(d["U"])), "q_missing": int(d.get("q_missing", 0))}
                     for nm, d in (("calibration", cal), ("test", test))}
    return res


def robustness(lave_tests, vqa_tests, names):
    rows = {h: {"lave": lave_tests[h]["verdict"], "vqa": vqa_tests[h]["verdict"],
                "same": _norm(lave_tests[h]["verdict"]) == _norm(vqa_tests[h]["verdict"])} for h in names}
    return {"rows": rows, "label_robust": all(r["same"] for r in rows.values())}


# ----------------------------------------------------------------------------- reports
_f = G._f


def _tests_md(T, names, labels):
    L = []
    for h in names:
        v = T[h]
        if "risk" in v and "delta" not in v:
            L.append(f"- **{h}** {labels[h]} {_f(v['risk'])} [{_f(v['ci95'][0])}, {_f(v['ci95'][1])}] → **{v['verdict']}**")
        else:
            nd = 1 if "right" in labels[h] else 3
            hol = T.get("holm", {}).get(h)
            L.append(f"- **{h}** {labels[h]} = {_f(v['delta'], nd, True)} [{_f(v['ci95'][0], nd, True)}, "
                     f"{_f(v['ci95'][1], nd, True)}] → **{v['verdict']}**"
                     + ("" if hol is None else f" (Holm: {'rejected' if hol else 'not rejected'})"))
    return L


G2_LABELS = {"G2-H1": "risk of P2-cal on test", "G2-H2": "coverage P2-cal − S1-cal",
             "G2-H3": "right per 100 GATE-cal − P2-cal"}
F_LABELS = {"F-H1": "risk of Uv-cal on K18", "F-H2": "coverage Uv-cal − P2-cal",
            "F-H3": "request precision − unanswerable share"}


def report_sg2(r):
    L = ["# Part S-G2: G2 under VizWiz's own accuracy label (VQA accuracy ≥ 0.5)", "",
         "Rules: `docs/K18_FRESH_CONFIRM_PREDECLARATION.md` §5. `g2_eval.evaluate(K17, K16)` with both sets relabelled.", "",
         "## Readings under the second label", ""]
    L += _tests_md(r["vqa"]["tests"], ("G2-H1", "G2-H2", "G2-H3"), G2_LABELS)
    L += ["", "| Test | LAVE | VQA accuracy | same |", "|---|---|---|---|"]
    for h, row in r["robust"]["rows"].items():
        L.append(f"| {h} | {row['lave']} | {row['vqa']} | {'yes' if row['same'] else 'no'} |")
    L += ["", f"**Label-robust: {'yes' if r['robust']['label_robust'] else 'no'}**", "",
          "| Rule (test, VQA label) | coverage | risk | right per 100 |", "|---|---|---|---|"]
    for k, v in r["vqa"]["test"].items():
        L.append(f"| {k} | {_f(v['coverage'])} | {_f(v['risk'])} | {v['right_per_100']:.1f} |")
    L += ["", "| Cutoff (VQA label) | value |", "|---|---|"] + [f"| {k} | {_f(v, 4)} |" for k, v in r["vqa"]["cutoffs"].items()]
    L += ["", "## Agreement between the labels", "", "| Run | agree | Cohen's κ | right (LAVE) | right (VQA) |", "|---|---|---|---|---|"]
    for k, v in r["agreement"].items():
        L.append(f"| {k} | {v['agree']:.3f} | {_f(v['kappa'])} | {v['right_lave']:.3f} | {v['right_vqa']:.3f} |")
    return "\n".join(L) + "\n"


def report_f(r):
    T = r["tests"]
    L = ["# K18: fresh test of the real-photo rules (VizWiz-VQA)", "",
         f"Rules: `docs/K18_FRESH_CONFIRM_PREDECLARATION.md`. Calibration {r['n_cal']} (K16 + K17), test {r['n_test']} "
         "(K18, unseen). Nothing fitted on K18.", "", "## Cutoffs (fitted on calibration)", "", "| Cutoff | value |", "|---|---|"]
    L += [f"| {k} | {_f(v, 4)} |" for k, v in r["cutoffs"].items()]
    L += ["", "## Pre-declared readings (LAVE)", ""] + _tests_md(T, ("F-H1", "F-H2", "F-H3"), F_LABELS)
    L += [f"- F-H3 detail: request precision {_f(T['F-H3']['request_precision'])}, unanswerable share "
          f"{_f(T['F-H3']['unanswerable_share'])}", "- **Overall:** " + "; ".join(r["overall"])]
    if "vqa" in r:
        L += ["", "## Part S-K18: same readings under VQA accuracy", ""] + _tests_md(r["vqa"]["tests"], ("F-H1", "F-H2", "F-H3"), F_LABELS)
        L += [f"", f"**Label-robust: {'yes' if r['robust']['label_robust'] else 'no'}**"]
    L += ["", "## Rules on K18 (descriptive)", "", "| Rule | coverage | risk | right per 100 | Φ₁ | calibration risk |",
          "|---|---|---|---|---|---|"]
    for k, v in r["test"].items():
        L.append(f"| {k} | {_f(v['coverage'])} | {_f(v['risk'])} | {v['right_per_100']:.1f} | {_f(v['phi1'], 3, True)} "
                 f"| {_f(r['calibration'][k]['risk'])} |")
    L += ["", "## Guarantee check (2,000 resamples of calibration)", "",
          "| Rule | share kept (all) | share kept (certified) | none certified | median K18 risk |", "|---|---|---|---|---|"]
    for k, v in r["guarantee_check"].items():
        L.append(f"| {k} | {v['share_kept']:.3f} | {_f(v['share_kept_certified'])} | {v['none_certified']} | {_f(v['median_test_risk'])} |")
    tw = r["three_way_uv"]
    L += ["", f"## 3W-Uv (answer / request / abstain) — precision {_f(tw['request_precision'])}, recall "
          f"{_f(tw['request_recall'])}, wrong answers to unanswerable {tw['wrong_answers_to_unanswerable']}", "",
          "| Truth | answer | request | abstain |", "|---|---|---|---|"]
    for truth, row in tw["table"].items():
        L.append(f"| {truth} | {row['answer']} | {row['request']} | {row['abstain']} |")
    L += ["", "## By category (K18)", "", "| Category | n | P2-frozen cov / risk | P2-cal cov / risk | Uv-cal cov / risk |",
          "|---|---|---|---|---|"]
    for c, v in r["by_category"].items():
        L.append(f"| {c} | {v['n']} | " + " | ".join(f"{_f(v[p]['coverage'])} / {_f(v[p]['risk'])}"
                                                     for p in ("P2-frozen", "P2-cal", "Uv-cal")) + " |")
    if "agreement" in r:
        L += ["", "| Run | agree | κ |", "|---|---|---|"] + [f"| {k} | {v['agree']:.3f} | {_f(v['kappa'])} |" for k, v in r["agreement"].items()]
    s = r["sanity"]
    L += ["", f"Sanity (calibration vs K18): error rate {_f(s['calibration']['error_rate'])} vs {_f(s['test']['error_rate'])}; "
          f"unanswerable {_f(s['calibration']['unanswerable'])} vs {_f(s['test']['unanswerable'])}; mean U "
          f"{_f(s['calibration']['mean_U'])} vs {_f(s['test']['mean_U'])}."]
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- main
def main(argv):
    mode, out = argv[1], Path(argv[2]); out.mkdir(parents=True, exist_ok=True)
    if mode == "s-g2":
        k16, k17, g2 = argv[3], argv[4], json.loads(Path(argv[5]).read_text())
        (c, t), (te, _) = load(k17, "vqa"), load(k16, "vqa")
        r = {"vqa": G.evaluate(c, te, t)}
        r["robust"] = robustness(g2["tests"], r["vqa"]["tests"], ("G2-H1", "G2-H2", "G2-H3"))
        r["agreement"] = {nm: kappa(load(p)[0]["right"], load(p, "vqa")[0]["right"]) for nm, p in (("K16", k16), ("K17", k17))}
        name = "S_G2_report"; md = report_sg2(r)
    else:
        k16, k17, k18 = argv[3], argv[4], argv[5]
        (a, t), (b, _), (te, _) = load(k16), load(k17), load(k18)
        r = evaluate_f(concat(a, b), te, t)
        (av, _), (bv, _), (tv, _) = load(k16, "vqa"), load(k17, "vqa"), load(k18, "vqa")
        r["vqa"] = evaluate_f(concat(av, bv), tv, t)
        r["robust"] = robustness(r["tests"], r["vqa"]["tests"], ("F-H1", "F-H2", "F-H3"))
        r["agreement"] = {nm: kappa(load(p)[0]["right"], load(p, "vqa")[0]["right"])
                          for nm, p in (("K16", k16), ("K17", k17), ("K18", k18))}
        name = "K18_report"; md = report_f(r)
    (out / f"{name}.json").write_text(json.dumps(r, indent=1, default=float))
    (out / f"{name}.md").write_text(md); print(md); print("K18_EVAL_OK")


if __name__ == "__main__":
    main(sys.argv)
