import numpy as np
import innov_eval as E


def test_ltt_extremes():
    s = np.arange(300) / 300
    assert E.ltt_cutoff(s, np.ones(300, bool)) == -np.inf           # all wrong -> nothing passes
    assert E.ltt_cutoff(s, np.zeros(300, bool)) == s.max()           # all right -> everything passes


def test_ltt_keeps_promise_at_population_level():
    rng = np.random.default_rng(0); kept = []
    for _ in range(500):                                             # true risk at cutoff t is 0.3 * t
        s = rng.random(300); w = rng.random(300) < s * 0.6
        t = E.ltt_cutoff(s, w)
        kept.append(0.3 * min(max(t, 0), 1) <= 0.20)
    assert np.mean(kept) >= 0.90


def test_group_cutoff_is_no_looser_than_each_group():
    rng = np.random.default_rng(1)
    g1 = (rng.random(200), rng.random(200) < 0.1); g2 = (rng.random(200), rng.random(200) < 0.5)
    assert E.ltt_cutoff_groups([g1, g2]) <= max(E.ltt_cutoff(*g1), E.ltt_cutoff(*g2))
