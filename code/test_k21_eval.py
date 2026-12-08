"""Tests for code/k21_eval.py on synthetic notebook outputs (no Kaggle data needed), plus one check on the frozen K20
cases file.  python -m pytest -q code/test_k21_eval.py"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import innov_eval as IE  # noqa: E402
import k21_eval as E  # noqa: E402

HD = 8
VERS = ["clean", "blur", "occlude", "lowlight", "blur05", "occ025", "dark060"]
P_RIGHT = {"clean": 0.7, "blur": 0.35, "occlude": 0.4, "lowlight": 0.4, "blur05": 0.6, "occ025": 0.6, "dark060": 0.6}


def _write_part(d, name, specs, rng, given, stored, max_cands=4, drop_judge=0, hd=HD):
    """specs: [(split, item, versions, a0_given)]. Writes jobs/cands/judge/items_refs/feat_000.npz/k21_meta.json."""
    d.mkdir(parents=True, exist_ok=True)
    u = np.ones(hd) / np.sqrt(hd)
    jobs, cands, judge, ck, hid, jk, img, refs = [], [], [], [], [], [], [], {}
    for sp, it, versions, a0g in specs:
        refs[f"{sp}|{it}"] = ["red", "red", "red"]
        for v in versions:
            key = f"{sp}|{it}|{v}"
            n = int(rng.integers(1, max_cands + 1))
            right_ci = int(rng.integers(0, n)) if rng.random() < P_RIGHT[v] + 0.15 * (n - 1) / 3 else -1
            texts = ["red" if ci == right_ci else f"blue{ci}" for ci in range(n)]
            jobs.append({"key": key, "split": sp, "item": it, "version": v, "a0_given": a0g, "a0": texts[0], "n_cands": n,
                         "samples": texts[1:], "seed": 0, "ve": float(rng.normal()), "q": float(rng.random()), "shard": "feat_000.npz"})
            for ci, t in enumerate(texts):
                wrong = t != "red"
                ckey = f"{key}|{ci}"
                cands.append({"ckey": ckey, "key": key, "ci": ci, "text": t, "is_first": ci == 0, "s1_tf": float(-wrong + rng.normal(0, .7)),
                              "finite": True, "n_answer": 1, "shard": "feat_000.npz"})
                h = np.stack([(1.2 if wrong else -1.2) * u + rng.normal(0, 1, hd) for _ in range(3)])
                ck.append(ckey); hid.append(h.astype(np.float16))
                if ci == 0 and a0g:
                    stored[key] = {"error": int(wrong), "error_vqa": int(wrong)}
                else:
                    judge.append({"ckey": ckey, "text": t, "score": 0.0 if wrong else 1.0, "raw": "1" if wrong else "3", "unexpected": False})
            jk.append(key); img.append(((v != "clean") * 1.5 * u[::-1] + rng.normal(0, 1, hd)).astype(np.float16))
    if drop_judge:
        judge = judge[drop_judge:]
    with open(d / "jobs.jsonl", "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in jobs)
    with open(d / "cands.jsonl", "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in cands)
    with open(d / "judge.jsonl", "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in judge)
    (d / "items_refs.json").write_text(json.dumps({"part": name, "draw": {}, "refs": refs, "train_len": 100}))
    np.savez(d / "feat_000.npz", ckeys=np.array(ck), hid=np.stack(hid), jkeys=np.array(jk), img=np.stack(img))
    (d / "k21_meta.json").write_text(json.dumps({"sec_gen": 0.8, "sec_check": 0.6, "sec_samples": 0.9}))


def synth(tmp, seed=0, max_cands=4, drop_judge=0, nb=40, nf=40, hd=HD, b_items=None, write_only=False):
    rng = np.random.default_rng(seed)
    stored = {}
    b_items = b_items or [3000 + i for i in range(nb)]
    _write_part(tmp / "train_k20set", "train_k20set", [("fresh", i, VERS, True) for i in range(60)] +
                [("partA", 1000 + i, ["clean"], True) for i in range(30)], rng, True, stored, max_cands, hd=hd)
    _write_part(tmp / "train_new", "train_new", [("new", 2000 + i, VERS, False) for i in range(60)], rng, False, stored, max_cands, hd=hd)
    _write_part(tmp / "test", "test", [("partB", i, VERS, True) for i in b_items] +
                [("fresh2", 4000 + i, VERS, False) for i in range(nf)], rng, False, stored, max_cands, drop_judge, hd=hd)
    if write_only:
        return stored
    parts = {p: E.load_part(tmp / p) for p in E.PARTS}
    return E.build(parts, stored)


def k20_none(U):
    n = len(U["sf0"])
    return np.full(n, "none", dtype=object), np.zeros(n, bool), np.zeros(n, bool)


def k20b_none(nb=40):
    return {(3000 + i, c): ("none", False, False) for i in range(nb) for c in E.FIRST}


def test_policy_paths():
    inf = np.inf
    U = {"sf0": np.array([.1, .9, .9, .9, .9]), "wf0": np.array([False, True, True, True, True]),
         "sfm": np.array([.1, .2, .9, .9, .2]), "wfm": np.array([False, False, True, True, True]),
         "flag": np.array([False, False, True, True, True]),
         "sn0": np.array([inf, inf, .3, .9, .9]), "wn0": np.array([True, True, False, True, True]),
         "snm": np.array([inf, inf, .3, .2, .9]), "wnm": np.array([True, True, False, False, True])}
    p, w, r = E.policy(U, 0.5, True)
    assert list(p) == ["first", "re", "new", "new_re", "none"]
    assert list(w) == [False, False, False, False, False] and list(r) == [False, False, True, True, True]
    p, w, r = E.policy(U, 0.5, False)
    assert list(p) == ["first", "none", "new", "none", "none"]
    d = E.per100(*E.policy(U, 0.5, True))
    assert d["right"] == 80 and d["none"] == 20 and d["reanswered"] == 40 and d["requests"] == 60 and d["error_rate"] == 0


def test_certify_reduces_to_ltt():
    rng = np.random.default_rng(1)
    s = rng.random(800); w = rng.random(800) < 0.05 + 0.4 * s
    n = len(s)
    U = {"sf0": s, "wf0": w, "sfm": s, "wfm": w, "flag": np.zeros(n, bool), "sn0": np.full(n, np.inf), "wn0": np.ones(n, bool),
         "snm": np.full(n, np.inf), "wnm": np.ones(n, bool)}
    grid = np.quantile(s, E.GRID_LEVELS)
    t, trace = E.certify(U, grid, reanswer=True)
    assert t == IE.ltt_cutoff(s, w, grid=grid)
    assert trace[-1]["p"] > E.DELTA or trace[-1]["lam"] == max(grid)


def test_paired_and_error_test():
    q = np.repeat(np.arange(50), 4)
    a = np.zeros(200); b = np.zeros(200)
    bidx = E.D._boot_idx(50, 500)
    r = E.paired(q, a, b, bidx)
    assert r["delta_per100"] == 0 and r["p_one_sided"] == 1.0 and r["verdict"] == "not supported"
    r = E.paired(q, a + 100, b, bidx)
    assert r["delta_per100"] == 100 and r["ci95"] == [100, 100] and r["p_one_sided"] == 0 and r["verdict"] == "supported"
    path = np.array(["first"] * 90 + ["none"] * 10, dtype=object); wr = np.zeros(100, bool); wr[:5] = True
    e = E.error_test(path, wr)
    assert e["answered"] == 90 and e["wrong"] == 5 and e["verdict"] == "kept"
    wr[:17] = True
    assert E.error_test(path, wr)["verdict"] == "kept (point only)"
    wr[:30] = True
    assert E.error_test(path, wr)["verdict"] == "broken"


def test_adoption_rule():
    tb = {"K21-H1": {"final": "supported"}, "K21-H3": {"verdict": "kept (point only)"}}
    tf = {"K21-C1": {"delta_per100": 0.5}}
    assert E.adoption(tb, tf)["adopt_v2"]
    assert not E.adoption(tb, {"K21-C1": {"delta_per100": -0.1}})["adopt_v2"]
    assert not E.adoption({**tb, "K21-H3": {"verdict": "broken"}}, tf)["adopt_v2"]
    assert not E.adoption({**tb, "K21-H1": {"final": "supported by the CI, not after Holm"}}, tf)["adopt_v2"]


def test_end_to_end_synthetic(tmp_path):
    T, J = synth(tmp_path)
    assert T["labeled"].all() and T["ok"].all()
    rep = E.evaluate(T, J, k20b_none(), k20_none, b=300, min_train=500, expected_test=40 * 7 * 2)
    assert "stop" not in rep, rep.get("stop")
    assert rep["train_oof_auroc_S2"] > 0.75 and rep["photo_check"]["oof_auroc"] > 0.7 and rep["photo_check"]["used"]
    assert not rep["sampling_collapsed"] and rep["train_units"] == 60 * 4 * 2 + 30
    for name, h in (("TEST-B", "K21-H1"), ("TEST-fresh", "K21-C1")):
        R = rep[name]
        assert R["units"] == 160 and R["questions"] == 40
        P = R["pooled"]["v2"]
        assert abs(P["right"] + P["wrong"] + P["none"] - 100) < 1e-9
        assert R["pooled"]["k20"]["answered"] == 0 and R["tests"][h]["delta_per100"] == pytest.approx(P["right"])
        assert R["pooled"]["ceiling_first_or_new"] >= R["pooled"]["ceiling_first_photo"] >= R["pooled"]["plain"]["right"]
    assert rep["adoption"]["adopt_v2"] == (rep["TEST-B"]["tests"]["K21-H1"]["final"] == "supported"
                                           and rep["TEST-B"]["tests"]["K21-H3"]["verdict"] != "broken"
                                           and rep["TEST-fresh"]["tests"]["K21-C1"]["delta_per100"] > 0)
    sr = rep["stop_rule"]
    assert rep["reanswer"] == (sr["gain_right_per100"] >= E.STOP_GAIN)
    assert rep["t"] == (sr["t_with"] if rep["reanswer"] else sr["t_without"])
    # without re-answering, no unit takes a re-answer path
    if not rep["reanswer"]:
        assert rep["TEST-B"]["pooled"]["v2"]["reanswered"] == 0
    # TRAIN error of the certified policy is within the limit (it was certified on TRAIN)
    tw = sr["train_with"] if rep["reanswer"] else sr["train_without"]
    assert tw["error_rate"] is None or tw["error_rate"] <= 100 * E.ALPHA + 1e-9


def test_stops(tmp_path):
    T, J = synth(tmp_path / "a")
    assert "TRAIN question-versions" in E.evaluate(T, J, k20b_none(), k20_none, b=50, min_train=10_000)["stop"]
    assert "TEST incomplete" in E.evaluate(T, J, k20b_none(), k20_none, b=50, min_train=500, expected_test=10_000)["stop"]
    T2, J2 = synth(tmp_path / "b", drop_judge=3)
    assert "lack features or a label" in E.evaluate(T2, J2, k20b_none(), k20_none, b=50, min_train=500)["stop"]
    # a missing K20 decision on TEST-B stops the comparison
    kb = k20b_none(); kb.pop((3000, "blur"))
    assert "no K20 decision" in E.evaluate(T, J, kb, k20_none, b=50, min_train=500)["stop"]


def test_collapsed_sampling_turns_reanswer_off(tmp_path):
    T, J = synth(tmp_path, max_cands=1)
    rep = E.evaluate(T, J, k20b_none(), k20_none, b=50, min_train=500)
    assert rep["sampling_collapsed"] and not rep["reanswer"] and rep["TEST-B"]["pooled"]["v2"]["reanswered"] == 0


def test_k20_cases_match_frozen_report():
    p = E.FALLBACK / "report" / "K20_cases.csv"
    if not p.exists():
        pytest.skip("K20_FALLBACK not present")
    kb = E.k20_cases(p)
    assert len(kb) == 273 * 4
    path = np.array([v[0] for v in kb.values()], dtype=object); wr = np.array([v[1] for v in kb.values()]); rq = np.array([v[2] for v in kb.values()])
    d = E.per100(path, wr, rq)
    rep = E._json(E.FALLBACK / "report" / "K20_report.json")["pooled"]["dau"]
    assert d["right"] == pytest.approx(rep["right"]) and d["answered"] == pytest.approx(rep["answered"])
    assert d["requests"] == pytest.approx(rep["requests"]) and d["error_rate"] == pytest.approx(rep["error_rate"])
    assert d["right_new"] == pytest.approx(rep["right_new"])


@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")   # unclosed files inside the frozen k20_eval.load
@pytest.mark.filterwarnings("ignore::ResourceWarning")
def test_k20_on_k21_reproduces_frozen_cases():
    """K20's refit applied through k21_eval's path to K20's own TEST-B features must give K20_cases.csv exactly."""
    k20_dir = E.INNOV / "K20_outputs"
    if not (k20_dir / "meta.jsonl").exists() or not (E.FALLBACK / "report" / "K20_cases.csv").exists():
        pytest.skip("K20 outputs not present")
    loaded = E.K20E.load(k20_dir)
    rows, hid, img = loaded
    kf = E.k20_fit(k20_dir, "lave", loaded)
    assert kf["t"] == pytest.approx(E._json(E.FALLBACK / "report" / "K20_report.json")["t"])
    rb = [r for r in rows if r["split"] == "partB"]
    H = np.zeros((len(rb), 3, hid[rb[0]["key"]].shape[0]), np.float32)
    for n, r in enumerate(rb):
        H[n, E.L20] = hid[r["key"]]
    T = {"key": [r["key"] for r in rb], "ckey": [r["key"] + "|0" for r in rb], "ci": np.zeros(len(rb), int), "H": H,
         "s1": E.E19._num([r.get("s1_tf") for r in rb]), "ok": np.array([bool(r.get("finite")) for r in rb]),
         "labeled": np.array([r["lab"] is not None for r in rb]), "wrong": np.array([bool(r["lab"]["error"]) for r in rb]),
         "wrong_vqa": np.array([bool(r["lab"]["error_vqa"]) for r in rb])}
    J = {"jobs": {r["key"]: {**r, "a0_given": True, "n_cands": 1} for r in rb}, "img": {r["key"]: img[r["key"]] for r in rb},
         "cands": {r["key"]: [n] for n, r in enumerate(rb)}}
    U = E.units(T, J, np.zeros(len(rb)), T["wrong"], {}, ("partB",))
    (p, w, q), _ = E.k20_on_k21(kf, T, J, U)
    kb = E.k20_cases()
    got = [(p[n], bool(w[n]), bool(q[n])) for n in range(len(p))]
    exp = [kb[(int(i), c)] for i, c in zip(U["item"], U["cond"])]
    assert len(got) == 1092 and got == exp


@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
@pytest.mark.filterwarnings("ignore::ResourceWarning")
def test_run_all_wiring(tmp_path, monkeypatch):
    """run_all end to end on a small synthetic K21 root with real-size features, against the real frozen K20 files.
    Stored first-answer labels come from the synthetic generator (patched into K20E.load's rows)."""
    k20_dir = E.INNOV / "K20_outputs"
    if not (k20_dir / "meta.jsonl").exists() or not (E.FALLBACK / "report" / "K20_cases.csv").exists():
        pytest.skip("K20 outputs not present")
    b_items = sorted({i for i, _ in E.k20_cases()})[:30]
    stored = synth(tmp_path / "k21", hd=3584, b_items=b_items, nf=30, write_only=True)
    real_load = E.K20E.load

    def load_plus(d):
        rows, hid, img = real_load(d)
        have = {r["key"] for r in rows}
        rows = rows + [{"key": k, "split": k.split("|")[0], "item": int(k.split("|")[1]), "version": k.split("|")[2], "lab": v,
                        "finite": False} for k, v in stored.items() if k not in have]     # finite False: K20's own fit skips them
        return rows, hid, img
    monkeypatch.setattr(E.K20E, "load", load_plus)
    rep = E.run_all(tmp_path / "out", tmp_path / "k21", k20_dir, b=200, expected=(30 + 30) * 7, min_train=500)
    assert "stop" not in rep, rep.get("stop")
    for f in ("K21_report.json", "K21_report.md", "K21_cases.csv"):
        assert (tmp_path / "out" / f).exists()
    js = E._json(tmp_path / "out" / "K21_report.json")
    assert {"sanity", "times", "vqa_label", "adoption", "TEST-B", "TEST-fresh"} <= set(js)
    assert js["sanity"]["k20_refit_t"] == pytest.approx(E._json(E.FALLBACK / "report" / "K20_report.json")["t"])
    assert js["times"]["TEST-B"]["v2_mean_sec_per_unit"] >= 0.8 + 0.6
    assert js["vqa_label"]["label"] == "vqa" and "TEST-B" in js["vqa_label"]
    with open(tmp_path / "out" / "K21_cases.csv") as fh:
        assert sum(1 for _ in fh) == 1 + 2 * 30 * 4
