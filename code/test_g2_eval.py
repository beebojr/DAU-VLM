import numpy as np

import g2_eval as G
import vizwiz_eval as VZ


def _data(n=500, seed=1, all_wrong=False):
    rng = np.random.default_rng(seed)
    unans = rng.uniform(size=n) < 0.3
    U = np.clip(rng.uniform(size=n) * 0.7 + 0.3 * unans, 0, 1)
    right = (rng.uniform(size=n) > 1.3 * U) & ~unans
    if all_wrong:
        right[:] = False
    q = np.clip(rng.uniform(size=n) - 0.5 * unans + 0.2, 0, 1)
    d = {"U": U, "q": q, "right": right, "unans": unans, "f1": rng.uniform(size=n) < 0.5,
         "category": np.where(unans, "unanswerable", rng.choice(["yes/no", "number", "other"], n))}
    for k in VZ.SIG:
        d[k] = U + rng.normal(scale=0.2, size=n)
    return d


def test_cutoffs_and_h1_on_easy_data():
    r = G.evaluate(_data(seed=1), _data(seed=2), 0.4114, b=300, gb=50)
    assert r["cutoffs"]["t_U"] is not None and r["test"]["P2-cal"]["coverage"] > 0
    h1 = r["tests"]["G2-H1"]
    exp = ("kept" if h1["ci95"][1] <= 0.2 else "kept (point only)" if h1["risk"] <= 0.2 else "broken")
    assert h1["verdict"] == exp
    assert r["test"]["P0"]["coverage"] == 1.0


def test_family_verdicts_follow_intervals():
    r = G.evaluate(_data(seed=3), _data(seed=4), 0.4114, b=300, gb=50)
    T = r["tests"]
    for h in ("G2-H2", "G2-H3"):
        lo, d = T[h]["ci95"][0], T[h]["delta"]
        assert T[h]["verdict"] == ("supported" if lo > 0 else "directional" if d > 0 else "not supported")
    assert set(T["holm"]) == {"G2-H2", "G2-H3"}
    assert abs(T["G2-H2"]["delta"] - (r["test"]["P2-cal"]["coverage"] - r["test"]["S1-cal"]["coverage"])) < 1e-12
    assert sum(v["n"] for v in r["by_category"].values()) == r["n_test"]
    assert "G2" in G.report(r)


def test_not_certified_when_every_calibration_answer_is_wrong():
    r = G.evaluate(_data(seed=5, all_wrong=True), _data(seed=6), 0.4114, b=100, gb=20)
    assert r["cutoffs"]["t_U"] is None and r["tests"]["G2-H1"]["verdict"] == "not certified"
    assert r["test"]["P2-cal"]["coverage"] == 0.0
    assert r["guarantee_check"]["P2-cal"]["none_certified"] == 20
    assert r["guarantee_check"]["P2-cal"]["share_kept_certified"] is None


def test_gate_answers_only_answerable_looking_questions():
    cal, test = _data(seed=7), _data(seed=8)
    f = G.fit(cal, 0.4114)
    a = G.answers(test, f)["GATE-cal"]
    assert not (a & (test["q"] < G.GATE)).any()
