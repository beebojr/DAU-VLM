"""Read the Kaggle runs for E8 (K11b), E11 (K12) and E12 (K13) by the rules in docs/E_SERIES_PREDECLARATION.md.

  python code/innov_eval4.py e8  <out_dir> <k11b_quality.csv>
  python code/innov_eval4.py e11 <out_dir> <K12_outputs dir> [<extras dir, default = same>]
  python code/innov_eval4.py e12 <out_dir> <K13_outputs dir>
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import decision_policy as D  # noqa: E402
import innov_eval as E  # noqa: E402
import innov_eval3 as E3  # noqa: E402
import quality_v2 as Q  # noqa: E402
import run_decision as R  # noqa: E402
import stress_eval as S  # noqa: E402

FROZEN = ROOT / "results/innovation/frozen_policies.json"
FROZEN_SHA = "f302e10b4c89e2103d52d60745035b7bde9b85ec5e1d0185ecc222086f3722be"
f = E.f


def _ci(v):
    return E._ci(v)


# ----------------------------------------------------------------------------- E8
def e8(csv_path):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    rows = list(csv.DictReader(open(csv_path)))
    feat = {(int(r["item"]), r["tag"]): [float(r[k]) for k in Q.FEATURES] for r in rows}
    s, ra, rt, ex, it = R.load_d02(E.K06B, E.K07, "lave"); d = R.make(s, ra, rt, it, 10)
    A, Bt = D.split_ab(d.wrong.astype(int), D.SPLIT_SEED)
    iA, iB = [it[j] for j in A], [it[j] for j in Bt]
    Xa = np.array([feat[(i, t)] for i in iA for t in Q.TRAIN_TAGS]); ya = [Q.EDITS[t][0] for i in iA for t in Q.TRAIN_TAGS]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(Xa, ya)
    acc = {}
    for t in Q.TEST_TAGS:
        p = clf.predict(np.array([feat[(i, t)] for i in iB]))
        acc[t] = {"class": Q.EDITS[t][0], "accuracy": float((p == Q.EDITS[t][0]).mean()),
                  "called": {c: int((p == c).sum()) for c in ("clean", "blur", "occlude", "lowlight")}}
    h1 = "supported" if min(v["accuracy"] for v in acc.values()) >= 0.95 else "not supported"
    det = {c: clf.predict(np.array([feat[(i, Q.K09_TAG[c])] for i in iB])) for c in Q.K09_TAG}
    r3 = E.e3(det)
    clean_all = sorted(((feat[(i, "clean")][0], i) for i in it))
    low = [i for _, i in clean_all[:int(round(0.05 * len(it)))]]
    pl = clf.predict(np.array([feat[(i, "clean")] for i in low]))
    h3 = {"n": len(low), "called_blur": int((pl == "blur").sum()),
          "called": {c: int((pl == c).sum()) for c in ("clean", "blur", "occlude", "lowlight")}, "items": low}
    return {"E8_H1": {"by_tag": acc, "verdict": h1}, "E8_H2": r3["E4_H2"], "E3_with_v2": r3["summary"], "E8_H3": h3}


def report_e8(r):
    L = ["# E8 detector that does not memorise our edits (K11b)", "",
         "| Held-out edit (Part B) | true class | accuracy | called clean / blur / occlude / lowlight |", "|---|---|---|---|"]
    for t, v in r["E8_H1"]["by_tag"].items():
        c = v["called"]
        L.append(f"| {t} | {v['class']} | {v['accuracy']:.1%} | {c['clean']} / {c['blur']} / {c['occlude']} / {c['lowlight']} |")
    e = r["E8_H2"]; h3 = r["E8_H3"]
    L += ["", f"**E8-H1 {r['E8_H1']['verdict']}.**", "",
          f"**E8-H2:** with the v2 detector on K09's edits (never seen in training), blur keeps risk ≤ 0.20 in {e['blur_share']:.0%} "
          f"of 200 halvings; clean coverage {f(e['clean_cov_detected'])} vs ideal {f(e['clean_cov_ideal'])} → **{e['verdict']}**.", "",
          f"**E8-H3 (descriptive):** of the {h3['n']} least sharp clean pictures, the detector calls {h3['called_blur']} blur "
          f"(clean {h3['called']['clean']}, occlude {h3['called']['occlude']}, lowlight {h3['called']['lowlight']}). "
          "Look at `least_sharp_contact_sheet.png` to judge whether they are really blurry.", ""]
    return "\n".join(L)


# ----------------------------------------------------------------------------- E11
def frozen():
    b = FROZEN.read_bytes()
    assert hashlib.sha256(b).hexdigest() == FROZEN_SHA, "frozen_policies.json changed after it was frozen: STOP"
    return json.loads(b)


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n; den = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [float((c - h) / den), float((c + h) / den)]


def e11(ans_dir, ext_dir=None, b=D.B):
    fz = frozen()
    s, ra, rt, ex, it = R.load_d02(ans_dir, ext_dir or ans_dir, "lave")
    X = np.column_stack([s[k] for k in fz["signals_full"]]).astype(float)
    Xc = np.column_stack([s[k] for k in fz["signals_cheap"]]).astype(float)
    U, Uc, single = E3.apply_lr(fz["U"], X), E3.apply_lr(fz["U_cheap"], Xc), s[fz["best_single"]]
    wrong = ~ra; n = len(ra)
    idx = D._boot_idx(n, b)
    # C1
    au, aus = D.auroc(U, wrong), D.auroc(single, wrong)
    bt1 = np.array([D.auroc(U[k], wrong[k]) - D.auroc(single[k], wrong[k]) for k in idx])
    c1 = {"auroc_U": au, "auroc_single": aus, "delta": au - aus, "ci95": _ci(bt1), "p": float((bt1 <= 0).mean())}
    c1["verdict"] = "supported" if c1["ci95"][0] > 0 else "directional" if c1["delta"] > 0 else "not supported"
    # C2
    ans = U <= fz["t_answer"]
    def rk(m, w): return w[m].mean() if m.any() else np.nan
    bt2 = np.array([rk(ans[k], wrong[k]) - wrong[k].mean() for k in idx])
    c2 = {"error_always": float(wrong.mean()), "risk": float(wrong[ans].mean()), "coverage": float(ans.mean()),
          "delta": float(wrong[ans].mean() - wrong.mean()), "ci95": _ci(bt2[~np.isnan(bt2)]), "p": float((bt2 >= 0).mean())}
    c2["verdict"] = "supported" if c2["ci95"][1] < 0 else "not supported"
    # C3
    al = U <= fz["t_ltt_020"]; k3, n3 = int(wrong[al].sum()), int(al.sum())
    c3 = {"risk": (k3 / n3) if n3 else None, "coverage": n3 / n, "wilson95": wilson(k3, n3),
          "verdict": "kept" if (n3 == 0 or k3 / n3 <= 0.20) else "broken"}
    # C4
    cz = fz["cascade"]
    expn = (Uc > cz["c_lo"]) & (Uc < cz["c_hi"])
    casc = (Uc <= cz["c_lo"]) | (expn & (U <= cz["t_full"]))
    e_c, e_f = E.eff(casc, ra), E.eff(ans, ra)
    dd = e_c - e_f; bt4 = dd[idx].mean(1)
    c4 = {"phi_cascade": float(e_c.mean()), "phi_full": float(e_f.mean()), "delta": float(dd.mean()), "ci95": _ci(bt4),
          "expensive_share": float(expn.mean()), "p": float((bt4 <= -0.02).mean())}
    c4["verdict"] = ("supported" if c4["ci95"][0] > -0.02 and c4["expensive_share"] <= 0.60 else
                     "directional" if c4["delta"] >= -0.02 and c4["expensive_share"] <= 0.60 else "not supported")
    # Holm over C1, C2, C4
    ps = sorted([("C1", c1["p"]), ("C2", c2["p"]), ("C4", c4["p"])], key=lambda x: x[1])
    holm, stop = {}, False
    for j, (name, p) in enumerate(ps):
        thr = 0.05 / (len(ps) - j)
        stop = stop or p > thr
        holm[name] = {"p": p, "threshold": thr, "rejects_null": not stop}
    pol = {"always answer": E.eff(np.ones(n, bool), ra), "U one cutoff (frozen)": e_f,
           "LTT cutoff (frozen)": E.eff(al, ra), "cascade (frozen)": e_c}
    return {"n": n, "C1": c1, "C2": c2, "C3": c3, "C4": c4, "holm": holm,
            "policies": {k: {**E.summ(v), "phi1_ci95": _ci(v[idx].mean(1))} for k, v in pol.items()}}


def report_e11(r):
    c1, c2, c3, c4 = r["C1"], r["C2"], r["C3"], r["C4"]
    L = [f"# E11 fresh confirmatory test (K12: {r['n']} never-used A-OKVQA train questions, frozen rules)", "",
         "| Policy | answered | coverage | risk | Φ₁ [95% CI] |", "|---|---|---|---|---|"]
    for k, m in r["policies"].items():
        L.append(f"| {k} | {m['answered']} | {f(m['coverage'])} | {f(m['risk'])} | {f(m['phi1'], True)} "
                 f"[{f(m['phi1_ci95'][0], True)}, {f(m['phi1_ci95'][1], True)}] |")
    L += ["",
          f"- **C1 combining:** AUROC(U) {f(c1['auroc_U'])} vs frozen best single {f(c1['auroc_single'])}: {f(c1['delta'], True)} "
          f"[{f(c1['ci95'][0], True)}, {f(c1['ci95'][1], True)}] → **{c1['verdict']}**",
          f"- **C2 abstain helps:** risk {f(c2['risk'])} at coverage {f(c2['coverage'])} vs always-answer error {f(c2['error_always'])}: "
          f"{f(c2['delta'], True)} [{f(c2['ci95'][0], True)}, {f(c2['ci95'][1], True)}] → **{c2['verdict']}**",
          f"- **C3 guarantee:** risk {f(c3['risk'])} at coverage {f(c3['coverage'])} (Wilson 95% [{f(c3['wilson95'][0])}, "
          f"{f(c3['wilson95'][1])}]) → **{c3['verdict']}**",
          f"- **C4 cascade:** Φ₁ {f(c4['phi_cascade'], True)} vs {f(c4['phi_full'], True)}: {f(c4['delta'], True)} "
          f"[{f(c4['ci95'][0], True)}, {f(c4['ci95'][1], True)}], expensive share {c4['expensive_share']:.1%} → **{c4['verdict']}**",
          "", "Holm across C1, C2, C4: " + "; ".join(f"{k} p = {v['p']:.4f} (threshold {v['threshold']:.4f}) → "
                                                   f"{'holds' if v['rejects_null'] else 'does not hold'}" for k, v in r["holm"].items()), ""]
    return "\n".join(L)


# ----------------------------------------------------------------------------- E12
def e12(k13_dir, b=D.B):
    k13_dir = Path(k13_dir)
    acts = {r["item"]: r for r in map(json.loads, open(k13_dir / "k13_actions.jsonl"))}
    jd = {(j["item"], j["action"]): j["score"] for j in json.load(open(k13_dir / "k13_judge.json"))}
    clean = S.fit_clean(E.K06B, E.K07)
    d = clean["data"]; it = d.items
    assert sorted(acts) == sorted(it), "K13 covers different questions than D02"
    w = d.wrong.astype(int); A, Bt = D.split_ab(w, D.SPLIT_SEED)
    X = np.column_stack([d.signals[k] for k in E.FULL]).astype(float)
    oofA = D.oof_scores(X[A], w[A], D.SPLIT_SEED)
    t_ans = clean["t_answer"]
    feats, right, avail = {}, {}, {}
    for a, key in (("zoom", "a_zoom"), ("sub", "a_sub")):
        av = np.array([acts[i][key] is not None and acts[i][key] != "" for i in it])
        s1 = np.array([-(acts[i][f"{a}_mean_logp"] or 0.0) for i in it])
        s2 = np.array([1 - (acts[i][f"{a}_p_yes"] if acts[i][f"{a}_p_yes"] is not None else 0.0) for i in it])
        feats[a] = np.column_stack([s1, s2]); avail[a] = av
        right[a] = np.array([jd.get((i, key), 0.0) >= 0.5 for i in it]) & av

    def v_scores(a):
        """Part-A out-of-fold V and Part-B V for action a (missing action -> +inf)."""
        mA = avail[a][A]; ya = (~right[a][A]).astype(int)
        oof = np.full(len(A), np.inf); vB = np.full(len(Bt), np.inf)
        oof[mA] = D.oof_scores(feats[a][A][mA], ya[mA], D.SPLIT_SEED)
        model = D._fit(feats[a][A][mA], ya[mA], D.SPLIT_SEED)
        mB = avail[a][Bt]; vB[mB] = model.predict_proba(feats[a][Bt][mB])[:, 1]
        return oof, vB

    V = {a: v_scores(a) for a in ("zoom", "sub")}

    def policy(names):
        oofA = np.min([V[a][0] for a in names], axis=0); chA = np.argmin([V[a][0] for a in names], axis=0)
        vB = np.min([V[a][1] for a in names], axis=0); chB = np.argmin([V[a][1] for a in names], axis=0)
        highA = D.oof_scores(X[A], w[A], D.SPLIT_SEED) > t_ans
        rightA = np.array([right[names[c]][A][j] for j, c in enumerate(chA)])
        fin = np.isfinite(oofA) & highA
        t_v = D.choose_t_answer(oofA[fin], ~rightA[fin], 0.20) if fin.any() else -np.inf
        UB = clean["U_B"]
        act = np.where(UB <= t_ans, "a0", np.where(vB <= t_v, "action", "abstain"))
        rB = np.array([right[names[c]][Bt][j] for j, c in enumerate(chB)])
        e = np.zeros(len(Bt))
        e[act == "a0"] = np.where(d.right_a0[Bt][act == "a0"], 1.0, -1.0)
        e[act == "action"] = np.where(rB[act == "action"], 1.0, -1.0)
        return e, act, rB, t_v, chB

    e, act, rB, t_v, chB = policy(["zoom", "sub"])
    k = int((act != "abstain").sum())
    m = np.zeros(len(Bt), bool); m[np.argsort(clean["U_B"], kind="mergesort")[:k]] = True
    e_m = E.eff(m, d.right_a0[Bt])
    idx = D._boot_idx(len(Bt), b)
    diff = e - e_m
    h1 = {"phi_R": float(e.mean()), "phi_matched": float(e_m.mean()), "delta": float(diff.mean()),
          "ci95": _ci(diff[idx].mean(1)), "answered": k, "by_action": int((act == "action").sum()), "t_v": t_v,
          "chosen_zoom": int(((act == "action") & (chB == 0)).sum()), "chosen_sub": int(((act == "action") & (chB == 1)).sum())}
    h1["verdict"] = "supported" if h1["ci95"][0] > 0 else "directional" if h1["delta"] > 0 else "not supported"
    ga = act == "action"; ra0 = d.right_a0[Bt][ga]; rr = rB[ga]
    w2r, r2w = int((~ra0 & rr).sum()), int((ra0 & ~rr).sum())
    h2 = {"given": int(ga.sum()), "wrong_to_right": w2r, "right_to_wrong": r2w, "mcnemar_p": D.mcnemar_exact(w2r, r2w)}
    h3 = {}
    for name, names in (("zoom only", ["zoom"]), ("sub-questions only", ["sub"])):
        e2, act2, *_ = policy(names)
        h3[name] = {"phi": float(e2.mean()), "by_action": int((act2 == "action").sum())}
    base = {"P2 (abstain, no action)": float(E.eff(clean["U_B"] <= t_ans, d.right_a0[Bt]).mean())}
    acc = {a: float(right[a][avail[a]].mean()) for a in right}
    return {"E12_H1": h1, "E12_H2": h2, "E12_H3": h3, "baseline": base, "action_accuracy_all": acc,
            "zoom_missing": int((~avail["zoom"]).sum())}


def report_e12(r):
    h1, h2 = r["E12_H1"], r["E12_H2"]
    L = ["# E12 acting on the kind of doubt: look closer and sub-questions (K13)", "",
         f"Accuracy of the new answers over all 545 questions: look closer {r['action_accuracy_all']['zoom']:.1%}, "
         f"sub-questions {r['action_accuracy_all']['sub']:.1%} (no box read on {r['zoom_missing']} questions).", "",
         f"- **E12-H1:** policy R Φ₁ {f(h1['phi_R'], True)} vs a0 on the same {h1['answered']} lowest-U questions "
         f"{f(h1['phi_matched'], True)}: {f(h1['delta'], True)} [{f(h1['ci95'][0], True)}, {f(h1['ci95'][1], True)}] → "
         f"**{h1['verdict']}**. Questions answered by an action: {h1['by_action']} (look closer {h1['chosen_zoom']}, "
         f"sub-questions {h1['chosen_sub']}).",
         f"- **E12-H2:** among the {h2['given']} action answers, wrong→right {h2['wrong_to_right']}, right→wrong "
         f"{h2['right_to_wrong']} (exact McNemar p = {h2['mcnemar_p']:.3f}).",
         "- **E12-H3 (descriptive):** " + "; ".join(f"{k} Φ₁ {f(v['phi'], True)} ({v['by_action']} action answers)"
                                                  for k, v in r["E12_H3"].items())
         + f"; abstain without actions (D02 P2) Φ₁ {f(r['baseline']['P2 (abstain, no action)'], True)}.", ""]
    return "\n".join(L)


def main(argv):
    mode, out = argv[0], Path(argv[1]); out.mkdir(parents=True, exist_ok=True)
    if mode == "e8":
        r = e8(argv[2]); rep = report_e8(r)
    elif mode == "e11":
        r = e11(argv[2], argv[3] if len(argv) > 3 else None); rep = report_e11(r)
    elif mode == "e12":
        r = e12(argv[2]); rep = report_e12(r)
    else:
        raise SystemExit(__doc__)
    (out / f"{mode.upper()}_report.md").write_text(rep)
    D.dump(r, out / f"{mode.upper()}_report.json")
    print(rep)


if __name__ == "__main__":
    main(sys.argv[1:])
