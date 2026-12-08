import numpy as np
import ece_eval as C


def test_ece_known_values():
    p = np.array([0.05, 0.05, 0.95, 0.95]); y = np.array([0, 0, 1, 1])
    assert abs(C.ece(p, y) - 0.05) < 1e-12           # each bin off by 0.05
    p = np.full(10, 0.3); y = np.array([1] * 3 + [0] * 7)
    assert C.ece(p, y) < 1e-12                       # one bin, exact
    assert abs(C.ece(np.full(4, 0.9), np.zeros(4)) - 0.9) < 1e-12


def test_ece_calibrated_sample_small():
    rng = np.random.default_rng(0); p = rng.uniform(size=200000); y = rng.uniform(size=p.size) < p
    assert C.ece(p, y) < 0.01 and C.ece(p, y, 10, True) < 0.01
