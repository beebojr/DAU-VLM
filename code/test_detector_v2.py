import numpy as np

import detector_v2 as V


def test_request_counts():
    out = np.array([1, 0, -1, 1, 0]); base = np.array([0, 0, 0, 1, 1]); rq = np.array([1, 1, 1, 1, 0], bool)
    c = V.request_counts(out, rq, base)
    assert (c["requests"], c["useful"], c["harmful"], c["neutral"]) == (4, 1, 1, 2)   # last case: not requested
    assert c["useful_per_request"] == 0.25


def test_fit_caps_clean_false_flags_and_roundtrips(tmp_path):
    rng = np.random.default_rng(0)
    q = np.repeat(np.arange(300), 4)
    dmg = np.tile([0, 1, 1, 1], 300)
    X = rng.normal(size=(len(q), 3)) + dmg[:, None] * 1.5
    fz = V.fit_d2(X, dmg, q)
    assert abs(fz["oof_clean_flag_rate"] - 0.10) < 0.02          # the cap holds out of fold
    assert fz["oof_damaged_flag_rate"] > 0.5
    p = tmp_path / "d2.json"; V.save(fz, p)
    import json
    fz2 = json.load(open(p))
    assert (V.flags(fz2, X) == V.flags(fz, X)).all()
    from sklearn.linear_model import LogisticRegression  # p_damaged equals sklearn on the same standardisation
    z = (X - np.array(fz["mean"])) / np.array(fz["scale"])
    lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(z, dmg)
    assert np.allclose(V.p_damaged(fz, X), lr.predict_proba(z)[:, 1], atol=1e-6)
