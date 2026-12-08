"""Tests for code/k22_eval.py on synthetic outputs.  python -m pytest -q code/test_k22_eval.py"""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k21_eval as E  # noqa: E402
import k22_eval as G  # noqa: E402
import test_k21_eval as TT  # noqa: E402


def synth22(tmp, seed=0, nconf=40, max_cands=4, drop_judge=0):
    rng = np.random.default_rng(seed)
    stored = {}
    TT._write_part(tmp / "train_k20set", "train_k20set", [("fresh", i, TT.VERS, True) for i in range(60)] +
                   [("partA", 1000 + i, ["clean"], True) for i in range(30)], rng, True, stored, max_cands)
    TT._write_part(tmp / "train_new", "train_new", [("new", 2000 + i, TT.VERS, False) for i in range(60)], rng, False, stored, max_cands)
    TT._write_part(tmp / "fresh3a", "fresh3a", [("fresh3a", 5000 + i, TT.VERS, False) for i in range(nconf // 2)], rng, False, stored, max_cands, drop_judge)
    TT._write_part(tmp / "fresh3b", "fresh3b", [("fresh3b", 6000 + i, TT.VERS, False) for i in range(nconf - nconf // 2)], rng, False, stored, max_cands)
    parts = {p: E.load_part(tmp / p) for p in ("train_k20set", "train_new", "fresh3a", "fresh3b")}
    return E.build(parts, stored)


def test_safe_policy_paths():
    inf = np.inf
    U = {"flag": np.array([False, False, True, True]), "sfm": np.array([.1, .9, .1, .1]), "wfm": np.array([False, True, False, False]),
         "snm": np.array([inf, inf, .2, .8]), "wnm": np.array([True, True, True, False]), "wf0": np.array([True, True, False, False]),
         "sf0": np.zeros(4)}
    p, w, r = G.safe(U, 0.5)
    assert list(p) == ["first", "none", "new", "none"] and list(w) == [False, False, True, False] and list(r) == [False, False, True, True]
    p, w, r = G.answer_all(U)
    assert list(p) == ["first", "first", "new", "new"] and list(w) == [False, True, True, False]
    p, w, r = G.plain(U)
    assert list(p) == ["first"] * 4 and list(w) == [True, True, False, False] and not r.any()


def test_certify_safe_matches_ltt_when_nothing_flagged():
    rng = np.random.default_rng(2)
    s = rng.random(900); w = rng.random(900) < 0.05 + 0.4 * s
    U = {"flag": np.zeros(900, bool), "sfm": s, "wfm": w, "snm": np.full(900, np.inf), "wnm": np.ones(900, bool)}
    grid = np.quantile(s, E.GRID_LEVELS)
    assert G.certify_safe(U, grid)[0] == E.IE.ltt_cutoff(s, w, grid=grid)


def test_agreement_features(tmp_path):
    T, J = synth22(tmp_path)
    X = G.agreement(T, J)
    assert X.shape == (len(T["key"]), G.N_EXTRA)
    assert ((X[:, 0] > 0) & (X[:, 0] <= 1)).all()                        # each candidate appears among its own answers
    assert (X[T["ci"] == 0, 2] == 1).all() and (X[T["ci"] > 0, 2] == 0).all()
    assert (X[:, 3] <= 1e-12).all()                                    # s1 gap to the best is never positive
    for k, idx in list(J["cands"].items())[:20]:
        assert (X[idx, 1] == len(idx)).all()


def test_end_to_end(tmp_path):
    T, J = synth22(tmp_path)
    rep = G.evaluate(T, J, b=300, expected=40 * 7, min_train=500, check_t=False)
    assert "stop" not in rep, rep.get("stop")
    R = rep["CONFIRM"]
    assert R["units"] == 160 and R["questions"] == 40 and not R["seen_before"]
    for s in ("plain", "v2", "v3_safe", "v3_all"):
        P = R["pooled"][s]
        assert abs(P["right"] + P["wrong"] + P["none"] - 100) < 1e-9
    assert R["pooled"]["v3_all"]["none"] <= 100 * R["failed_first_photos"] / 160 + 1e-9 or R["pooled"]["v3_all"]["answered"] > 95
    T_ = R["tests"]
    assert T_["K22-H1"]["delta_per100"] == pytest.approx(R["pooled"]["v3_safe"]["right"] - R["pooled"]["v2"]["right"])
    assert T_["K22-H3"]["delta_per100"] == pytest.approx(R["pooled"]["v3_all"]["right"] - R["pooled"]["plain"]["right"])
    assert T_["K22-H4"]["delta_per100"] == pytest.approx(R["pooled"]["plain"]["wrong"] - R["pooled"]["v3_all"]["wrong"])
    a = T_["adoption"]
    assert a["adopt_v3"] == (T_["K22-H1"]["final"] == "supported" and T_["K22-H2"]["verdict"] != "broken")
    tr = rep["train"]["pooled"]["v3_safe"]
    assert tr["error_rate"] is None or tr["error_rate"] <= 100 * E.ALPHA + 1e-9      # certified on TRAIN
    md = G.report_md(G.strip(rep))
    assert "CONFIRM" in md and "K22-H1" in md


def test_stops(tmp_path):
    T, J = synth22(tmp_path / "a")
    assert "CONFIRM incomplete" in G.evaluate(T, J, b=50, expected=10_000, min_train=500, check_t=False)["stop"]
    T2, J2 = synth22(tmp_path / "b", drop_judge=3)
    assert "lack features or a label" in G.evaluate(T2, J2, b=50, expected=40 * 7, min_train=500, check_t=False)["stop"]
    rep = G.evaluate(T, J, b=50, expected=40 * 7, min_train=500, k21_t=0.123, check_t=True)
    assert "recomputed v2 cutoff" in rep["stop"]
