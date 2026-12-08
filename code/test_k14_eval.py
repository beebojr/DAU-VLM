import numpy as np

import k14_eval as K


def _toy(n=400, seed=1):
    rng = np.random.default_rng(seed)
    Uc = rng.uniform(0, 1, n); Rc = rng.uniform(size=n) > Uc * 0.6          # low U -> mostly right
    Ub = rng.uniform(0, 1, n) * 0.7; Rb = rng.uniform(size=n) > 0.5          # blur: confident yet often wrong
    Ur = np.clip(Uc + 0.05, 0, 1); Rr = Rc & (rng.uniform(size=n) > 0.05)    # retake: a bit worse than clean
    f1 = {"clean": rng.uniform(size=n) < 0.6, "blur": np.ones(n, bool)}
    f2 = {"clean": rng.uniform(size=n) < 0.15, "blur": rng.uniform(size=n) < 0.95}
    return (Uc, Rc), {"blur": (Ub, Rb)}, {"blur": (Ur, Rr)}, f1, f2


def test_holm():
    assert K.holm({"a": 0.01, "b": 0.04}) == {"a": True, "b": True}
    assert K.holm({"a": 0.03, "b": 0.04}) == {"a": False, "b": False}
    assert K.holm({"a": 0.001, "b": 0.2}) == {"a": True, "b": False}


def test_clean_retake_is_the_same_picture():
    clean, shown, retake, f1, f2 = _toy()
    per = K.decide_all(clean, shown, retake, f1, f2, 0.4, ["blur"])
    # on clean cases a retake returns the same picture, so RC1 equals P2 there
    assert (per["clean"]["RC1"]["outcome"] == per["clean"]["P2"]["outcome"]).all()
    # on blur cases with every picture flagged, RC1 answers exactly from the retake
    Ur, Rr = retake["blur"]
    exp = np.where(Ur <= 0.4, np.where(Rr, 1, -1), 0)
    assert (per["blur"]["RC1"]["outcome"] == exp).all()


def test_evaluate_runs_and_reads():
    clean, shown, retake, f1, f2 = _toy()
    r = K.evaluate(clean, shown, retake, f1, f2, 0.4, ["blur"], b=300)
    T = r["tests"]
    assert set(T["holm"]) == {"H1", "H3"}
    for h in ("H1", "H3"):                                       # each verdict must follow its interval
        lo, d = T[h]["ci95"][0], T[h]["delta_right_per_100" if h == "H1" else "delta"]
        assert T[h]["verdict"] == ("supported" if lo > 0 else "directional" if d > 0 else "not supported")
    lo2, hi2 = T["H2"]["ci95"]; d2 = T["H2"]["delta"]                # amendment 2: non-inferiority, margin +0.05
    assert T["H2"]["verdict"] == ("kept" if hi2 < 0.05 else "kept (point only)" if d2 < 0.05 else "broken")
    assert abs(d2 - (r["per_condition"]["blur"]["RC1"]["risk"] - r["per_condition"]["clean"]["P2"]["risk"])) < 1e-12
    assert "H2_absolute_descriptive" in T
    assert r["requests"]["RC1"]["requests"] == int(f1["clean"].sum() + f1["blur"].sum())
    assert abs(T["needless_per_100_clean"]["RC1"] - 100 * f1["clean"].mean()) < 1e-9
    assert r["overall"]
    assert "K14" in K.report(r, None, {"t": 0.4, "frozen_detector_sha256": "x" * 12,
                                       "frozen_detector_v2_sha256": "y" * 12, "conditions_found": ["blur"]})
