"""K20: the final DAU-VLM on clear, blurred, covered and dark photos, read by docs/K20_FINAL_DAUVLM_PREDECLARATION.md.

  python code/k20_eval.py <out_dir> <K20_outputs> [--b 10000]

TRAIN = fresh 545 x 7 versions + Part A clear (stored labels); TEST = Part B 273 x 7 versions (stored labels for the
first photos, LAVE on the new answers generated in K20). The K19 recipe is fixed (layer 20 / position M / C 0.01;
stacker on probe logit, s1_tf, ve, q; photo check on layer-8 image features); nothing is fitted on TEST.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import decision_policy as D  # noqa: E402
import innov_eval as IE  # noqa: E402
import k14_eval as K  # noqa: E402
import k19_eval as E19  # noqa: E402
from k06_vse_rep import labels as k06_labels  # noqa: E402

INNOV = ROOT / "results" / "innovation"
INP = INNOV / "K20_inputs"
SEED = 20261126
C_PROBE = 0.01
POS_M = 2                       # positions saved: P, A, M
IMG_L8 = 1                      # image layers saved: 0, 8, 16
FIRST = ["clean", "blur", "occlude", "lowlight"]
NEW = {"clean": "clean", "blur": "blur05", "occlude": "occ025", "lowlight": "dark060"}
ALPHA = IE.ALPHA
MIN_TRAIN = 3000
K14_DIR = {"blur": "K14_blur_outputs", "occlude": "K14_occlude_outputs", "lowlight": "K14_lowlight_outputs",
           "blur05": "K14_blur05_outputs", "occ025": "K14_occ025_outputs", "dark060": "K14_dark060_outputs"}


# ----------------------------------------------------------------------------- loading
def _rows(p):
    return {json.loads(l)["item"]: json.loads(l) for l in open(p)}


def stored_labels():
    """(split, item, version) -> {"error", "error_vqa"} for every stored first answer."""
    out = {}
    k06 = _rows(INP / "K06b_run1" / "k06_rows.jsonl")
    for i, r in k06.items():
        out[("val", i, "clean")] = r
    for c in ("blur", "occlude", "lowlight"):
        for i, r in _rows(INP / f"K09_{c}" / "k06_rows.jsonl").items():
            out[("val", i, c)] = r
    for i, r in _rows(INNOV / "K12" / "k06_rows.jsonl").items():
        out[("fresh", i, "clean")] = r
    for v, d in K14_DIR.items():
        for i, r in _rows(INNOV / "K14" / d / "k06_rows.jsonl").items():
            out[("fresh", i, v)] = r
    return out


def load(k20_dir):
    k20_dir = Path(k20_dir)
    meta = [json.loads(l) for l in open(k20_dir / "meta.jsonl")]
    hid, img = {}, {}
    for s in sorted(k20_dir.glob("hid_*.npz")):
        z = np.load(s); zh, zi = z["hid"], z["img"]
        for k, key in enumerate(z["keys"].tolist()):
            hid[key], img[key] = zh[k, 0, POS_M].astype(np.float32), zi[k, IMG_L8].astype(np.float32)
        del zh, zi
    judge = {j["key"]: j for j in json.load(open(k20_dir / "judge_partB_new.json"))}
    refs = {i: r["refs"] for i, r in _rows(INP / "K06b_run1" / "k06b_answers.jsonl").items()}
    st = stored_labels()
    rows = []
    for m in meta:
        sp = "fresh" if m["split"] == "fresh" else "val"
        if m["split"] == "partB" and m["version"] in ("blur05", "occ025", "dark060"):
            j = judge.get(m["key"])
            lab = k06_labels(m["a0"], refs[m["item"]], j["score"]) if (j and m.get("a0") is not None) else None
        else:
            lab = st.get((sp, m["item"], m["version"]))
        rows.append({**m, "lab": lab})
    return rows, hid, img


def arrays(rows, hid, img, keep, label="lave"):
    sel = [r for r in rows if keep(r)]
    ok = [r for r in sel if r.get("finite") and r["lab"] is not None]
    lk = "error" if label == "lave" else "error_vqa"
    return {"key": [r["key"] for r in ok], "item": np.array([r["item"] for r in ok]),
            "split": [r["split"] for r in ok], "version": [r["version"] for r in ok],
            "X": np.stack([hid[r["key"]] for r in ok]), "IMG": np.stack([img[r["key"]] for r in ok]),
            "s1_tf": E19._num([r.get("s1_tf") for r in ok]), "ve": E19._num([r.get("ve") for r in ok]),
            "q": E19._num([r.get("q") for r in ok]), "wrong": np.array([int(r["lab"][lk]) == 1 for r in ok]),
            "dropped": len(sel) - len(ok)}


# ----------------------------------------------------------------------------- the final DAU-VLM
def _folds(y, groups):
    return list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y, groups))


def _stack_X(logit, d, ref):
    return np.column_stack([logit, E19.impute(d["s1_tf"], ref["s1_tf"]), E19.impute(d["ve"], ref["ve"]),
                            np.where(np.isfinite(d["q"]), d["q"], 0.5)])


def fit_dauvlm(tr):
    y = tr["wrong"].astype(int); groups = [f"{s}|{i}" for s, i in zip(tr["split"], tr["item"])]
    folds = _folds(y, groups)
    oof_logit = np.zeros(len(y))
    for a, b in folds:
        oof_logit[b] = E19.pipe(C_PROBE, tr["X"].shape[1], len(a)).fit(tr["X"][a], y[a]).decision_function(tr["X"][b])
    Xs = _stack_X(oof_logit, tr, tr)
    oof_S = np.zeros(len(y))
    for a, b in folds:
        st = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(Xs[a], y[a])
        oof_S[b] = st.predict_proba(Xs[b])[:, 1]
    probe = E19.pipe(C_PROBE, tr["X"].shape[1], len(y)).fit(tr["X"], y)
    stack = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(Xs, y)
    t = IE.ltt_cutoff(oof_S, tr["wrong"])
    return {"probe": probe, "stack": stack, "t": t, "ref": {"s1_tf": tr["s1_tf"], "ve": tr["ve"]},
            "oof_auroc": E19.auc(oof_S, tr["wrong"]), "n": int(len(y)), "train_error": float(tr["wrong"].mean())}


def score(fit, d):
    return fit["stack"].predict_proba(_stack_X(fit["probe"].decision_function(d["X"]), d, fit["ref"]))[:, 1]


def fit_photo_check(rows, img):
    fr = [r for r in rows if r["split"] == "fresh" and r["version"] in FIRST and r.get("finite")]
    X = np.stack([img[r["key"]] for r in fr]); y = np.array([int(r["version"] != "clean") for r in fr])
    groups = [r["item"] for r in fr]
    oof = np.zeros(len(y))
    for a, b in _folds(y, groups):
        oof[b] = E19.pipe(C_PROBE, X.shape[1], len(a)).fit(X[a], y[a]).decision_function(X[b])
    tau = float(np.quantile(oof[y == 0], 0.90))
    return {"model": E19.pipe(C_PROBE, X.shape[1], len(y)).fit(X, y), "tau": tau, "oof_auroc": E19.auc(oof, y),
            "train_clean_flag_rate": float((oof[y == 0] > tau).mean()), "train_damaged_flag_rate": float((oof[y == 1] > tau).mean())}


# ----------------------------------------------------------------------------- decisions on TEST
def decide(te, S, t, flag):
    """te: TEST arrays. Returns per (item, condition) the outcomes of Plain, AoA, DAU-VLM and cause-first."""
    idx = {(i, v): k for k, (i, v) in enumerate(zip(te["item"].tolist(), te["version"]))}
    items = sorted({i for i, v in idx if v == "clean"})
    out = {}
    for c in FIRST:
        res = {p: [] for p in ("plain", "aoa", "dau", "cf")}
        for i in items:
            f = idx.get((i, c)); n = idx.get((i, NEW[c]))
            wf = bool(te["wrong"][f]); sf = S[f] <= t
            sn = (S[n] <= t) if n is not None else False
            wn = bool(te["wrong"][n]) if n is not None else True
            fl = bool(flag[f])
            first = "wrong" if wf else "right_first"
            new = "wrong" if wn else "right_new"
            res["plain"].append((first, False))
            res["aoa"].append((first if sf else "none", False))
            res["dau"].append((first, False) if sf else ((new if sn else "none", True) if fl else ("none", False)))
            res["cf"].append(((new if sn else "none", True) if fl else ((first if sf else "none"), False)))
        out[c] = {p: {"outcome": np.array([o for o, _ in v]), "request": np.array([r for _, r in v])} for p, v in res.items()}
    return items, out


def per100(o, r):
    n = len(o)
    d = {k: 100 * float((o == k).sum()) / n for k in ("right_first", "right_new", "wrong", "none")}
    d["right"] = d["right_first"] + d["right_new"]; d["requests"] = 100 * float(r.sum()) / n
    a = o != "none"; d["answered"] = 100 * float(a.mean())
    d["error_rate"] = 100 * float((o[a] == "wrong").mean()) if a.any() else None
    return d


def evaluate(k20_dir, b=D.B, label="lave", loaded=None):
    rows, hid, img = loaded or load(k20_dir)
    tr = arrays(rows, hid, img, lambda r: r["split"] in ("fresh", "partA"), label)
    te = arrays(rows, hid, img, lambda r: r["split"] == "partB", label)
    if len(tr["key"]) < MIN_TRAIN:
        return {"stop": f"only {len(tr['key'])} TRAIN question-versions (< {MIN_TRAIN}): resume"}
    need = {(i, v) for i in set(te["item"].tolist()) for v in NEW.values()} | {(i, v) for i in set(te["item"].tolist()) for v in FIRST}
    have = set(zip(te["item"].tolist(), te["version"]))
    missing = sorted(x for x in need if x not in have)       # pre-declaration §7: every TEST question-version, incl. new photos
    if missing:
        return {"stop": f"{len(missing)} TEST question-versions lack features or a judged answer (e.g. {missing[:3]}): resume"}
    fit = fit_dauvlm(tr)
    pc = fit_photo_check(rows, img)
    use_pc = pc["oof_auroc"] >= 0.70
    S = score(fit, te)
    flag = (pc["model"].decision_function(te["IMG"]) > pc["tau"]) if use_pc else np.zeros(len(S), bool)
    items, dec = decide(te, S, fit["t"], flag)
    nq = len(items)
    rep = {"label": label, "n_train": fit["n"], "train_error": fit["train_error"], "train_dropped": tr["dropped"],
           "test_questions": nq, "test_dropped": te["dropped"], "t": fit["t"], "train_oof_auroc": fit["oof_auroc"],
           "photo_check": {k: v for k, v in pc.items() if k != "model"}, "photo_check_used": use_pc,
           "test_auroc_S": E19.auc(S, te["wrong"])}
    rep["per_condition"] = {c: {p: per100(dec[c][p]["outcome"], dec[c][p]["request"]) for p in dec[c]} for c in FIRST}
    pooled = {p: per100(np.concatenate([dec[c][p]["outcome"] for c in FIRST]),
                        np.concatenate([dec[c][p]["request"] for c in FIRST])) for p in ("plain", "aoa", "dau", "cf")}
    rep["pooled"] = pooled
    # photo check on TEST first photos
    idx = {(i, v): k for k, (i, v) in enumerate(zip(te["item"].tolist(), te["version"]))}
    rep["photo_check_test"] = {c: 100 * float(np.mean([flag[idx[(i, c)]] for i in items])) for c in FIRST}
    # tests: bootstrap over questions
    bi = D._boot_idx(nq, b)

    def m(p, c, f):
        o = dec[c][p]["outcome"]; r = dec[c][p]["request"]
        return f(o, r)

    right = lambda o, r: 100 * ((o == "right_first") | (o == "right_new"))  # noqa: E731
    reqs = lambda o, r: 100 * r.astype(float)  # noqa: E731
    h1 = right(dec["blur"]["dau"]["outcome"], None) - right(dec["blur"]["aoa"]["outcome"], None)
    v1 = np.array([h1[k].mean() for k in bi]); c1 = [float(np.percentile(v1, 2.5)), float(np.percentile(v1, 97.5))]
    q2 = np.stack([reqs(None, dec[c]["dau"]["request"]) - reqs(None, dec[c]["cf"]["request"]) for c in FIRST], 1)
    v2 = np.array([q2[k].mean() for k in bi]); c2 = [float(np.percentile(v2, 2.5)), float(np.percentile(v2, 97.5))]
    er = pooled["dau"]["error_rate"]
    T = {"K20-H1": {"delta_right_per100": float(h1.mean()), "ci95": c1, "p_one_sided": float((v1 <= 0).mean()),
                    "verdict": E19.verdict(float(h1.mean()), c1)},
         "K20-H2": {"delta_requests_per100": float(q2.mean()), "ci95": c2, "p_one_sided": float((v2 >= 0).mean()),
                    "dau_error_rate": er,
                    "verdict": (E19.verdict(float(q2.mean()), c2, better="down")
                                if er is not None and er <= 100 * ALPHA + 1e-9 else "not supported (limit broken)")}}
    T["holm"] = K.holm({h: T[h]["p_one_sided"] for h in ("K20-H1", "K20-H2")})
    for h in ("K20-H1", "K20-H2"):           # final reading: supported only if the CI rule holds AND Holm rejects
        T[h]["final"] = ("supported" if T[h]["verdict"] == "supported" and T["holm"][h]
                         else "supported by the CI, not after Holm" if T[h]["verdict"] == "supported" else T[h]["verdict"])
    o_all = np.concatenate([dec[c]["dau"]["outcome"] for c in FIRST]); a = o_all != "none"
    kk, nn = int((o_all[a] == "wrong").sum()), int(a.sum()); w = E19.QL.wilson(kk, nn)
    T["K20-H3"] = {"error_rate": 100 * kk / nn if nn else None, "wilson95": [100 * w[0], 100 * w[1]] if nn else None,
                   "per_condition": {c: rep["per_condition"][c]["dau"]["error_rate"] for c in FIRST},
                   "verdict": ("kept" if nn and w[1] <= ALPHA + 1e-12 else "kept (point only)" if nn and kk / nn <= ALPHA + 1e-12 else "broken")}
    rep["tests"] = T
    return rep


def run_all(k20_dir, b=D.B):
    loaded = load(k20_dir)
    rep = evaluate(k20_dir, b, "lave", loaded)
    if "stop" not in rep:
        vq = evaluate(k20_dir, b, "vqa", loaded)
        rep["vqa_label"] = {"tests": vq.get("tests"), "pooled": vq.get("pooled"), "t": vq.get("t"), "stop": vq.get("stop"),
                            "train_error": vq.get("train_error"), "train_oof_auroc": vq.get("train_oof_auroc"), "per_condition_error_rate":
                            {c: vq["per_condition"][c]["dau"]["error_rate"] for c in FIRST} if "per_condition" in vq else None}
        mp = json.load(open(Path(k20_dir) / "k20_meta.json")) if (Path(k20_dir) / "k20_meta.json").exists() else {}
        rep["time_seconds"] = {k: mp.get(k) for k in ("sec_gen", "sec_photo", "sec_blank", "sec_q")}
        if all(v is not None for v in rep["time_seconds"].values()):
            rep["time_seconds"]["dau_total"] = sum(rep["time_seconds"].values())
    return rep


# ----------------------------------------------------------------------------- report
NAMES = {"plain": "Plain Qwen", "aoa": "Answer or abstain (no new photo)", "dau": "DAU-VLM", "cf": "Ask whenever the photo looks damaged"}
CN = {"clean": "clear", "blur": "blurred", "occlude": "covered", "lowlight": "dark"}


def report_md(r):
    if r.get("stop"):
        return f"# K20\n\n**STOPPED:** {r['stop']}\n"
    f1 = lambda x: "–" if x is None else f"{x:.1f}"  # noqa: E731
    T = r["tests"]
    L = ["# K20: the final DAU-VLM on clear, blurred, covered and dark photos", "",
         f"Rules: `docs/K20_FINAL_DAUVLM_PREDECLARATION.md`. TRAIN {r['n_train']} question-versions (error {100*r['train_error']:.1f}%); "
         f"TEST {r['test_questions']} questions (Part B) × 4 first-photo conditions. Cutoff t = {r['t']:.3f}; TRAIN out-of-fold AUROC "
         f"{r['train_oof_auroc']:.3f}; photo check out-of-fold AUROC {r['photo_check']['oof_auroc']:.3f} (used: {r['photo_check_used']}).", "",
         "## Pre-declared tests", "",
         f"- **K20-H1** blurred photos, right answers per 100, DAU-VLM − answer-or-abstain: {T['K20-H1']['delta_right_per100']:+.1f} "
         f"[{T['K20-H1']['ci95'][0]:+.1f}, {T['K20-H1']['ci95'][1]:+.1f}] → **{T['K20-H1']['final']}** (Holm: {'rejected' if T['holm']['K20-H1'] else 'not rejected'})",
         f"- **K20-H2** new-photo requests per 100 (all four), DAU-VLM − cause-first: {T['K20-H2']['delta_requests_per100']:+.1f} "
         f"[{T['K20-H2']['ci95'][0]:+.1f}, {T['K20-H2']['ci95'][1]:+.1f}]; DAU-VLM error rate {f1(T['K20-H2']['dau_error_rate'])}% → **{T['K20-H2']['final']}** "
         f"(Holm: {'rejected' if T['holm']['K20-H2'] else 'not rejected'})",
         f"- **K20-H3** DAU-VLM error rate, all four: {f1(T['K20-H3']['error_rate'])}% (Wilson {f1(T['K20-H3']['wilson95'][0])}–{f1(T['K20-H3']['wilson95'][1])}) "
         f"→ **{T['K20-H3']['verdict']}**; per condition {({CN[c]: (None if v is None else round(v, 1)) for c, v in T['K20-H3']['per_condition'].items()})}", "",
         "## Per 100 test questions", "",
         "| Photo | Rule | right (first photo) | right (after new photo) | wrong | not answered | new photos asked | error rate (wrong ÷ answered) |",
         "|---|---|---|---|---|---|---|---|"]
    for c in FIRST:
        for p in ("plain", "aoa", "dau", "cf"):
            d = r["per_condition"][c][p]
            L.append(f"| {CN[c]} | {NAMES[p]} | {d['right_first']:.1f} | {d['right_new']:.1f} | {d['wrong']:.1f} | {d['none']:.1f} | {d['requests']:.1f} | {f1(d['error_rate'])}% |")
    L += ["", f"Photo check on the test first photos (flagged %): {({CN[c]: round(v, 1) for c, v in r['photo_check_test'].items()})}; "
          f"TEST AUROC of S {r['test_auroc_S']:.3f}."]
    if "time_seconds" in r:
        L.append(f"Time (median seconds, T4): {r['time_seconds']}")
    if "vqa_label" in r and r["vqa_label"].get("tests"):
        V = r["vqa_label"]["tests"]
        L.append(f"VQA-accuracy label (TRAIN error {100*r['vqa_label']['train_error']:.1f}%, out-of-fold AUROC "
                 f"{r['vqa_label']['train_oof_auroc']:.3f}, cutoff t = {r['vqa_label']['t']:.3f}; t = -inf means no cutoff could be "
                 f"certified and DAU-VLM answers nothing): H1 {V['K20-H1']['delta_right_per100']:+.1f} {V['K20-H1']['ci95']} {V['K20-H1']['verdict']}; "
                 f"H2 {V['K20-H2']['delta_requests_per100']:+.1f} {V['K20-H2']['ci95']} {V['K20-H2']['verdict']}; H3 {V['K20-H3']['verdict']} "
                 f"({f1(V['K20-H3']['error_rate'])}%)")
    return "\n".join(L) + "\n"


def main(argv):
    out, k20 = Path(argv[0]), Path(argv[1])
    b = int(argv[argv.index("--b") + 1]) if "--b" in argv else D.B
    r = run_all(k20, b)
    out.mkdir(parents=True, exist_ok=True)
    (out / "K20_report.json").write_text(json.dumps(E19._jsonable(r), indent=1))
    (out / "K20_report.md").write_text(report_md(r))
    print(report_md(r))


if __name__ == "__main__":
    main(sys.argv[1:])
