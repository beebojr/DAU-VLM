"""pytest suite for vse.py. Run: pytest -q

Reimplemented from arXiv:2606.31407; every hand-computed value below is re-derived here. Tie
handling is checked against an independent brute-force oracle (test_tie_mean_equals_brute_force_expectation),
and the module is unit-tested before trust.
"""
import itertools

import numpy as np
import pytest

from vse import (
    check_distance_matrix,
    cluster_weights,
    hac_labels,
    medoid,
    medoid_candidates,
    nli_to_distance,
    vse_dispersion,
    vse_result,
    vse_uncertainty,
)


def block_D(labels, P, intra=0.0):
    """Sample-level distance matrix from prototype-level distances P (same-cluster pairs at `intra`)."""
    labels = np.asarray(labels)
    m = len(labels)
    D = np.zeros((m, m))
    for i in range(m):
        for j in range(m):
            if i != j:
                D[i, j] = intra if labels[i] == labels[j] else P[labels[i]][labels[j]]
    return D


FIG6_LABELS = [0] * 4 + [1] * 3 + [2]                     # sizes 4/3/1 -> weights .5/.375/.125
FIG6_P = np.array([[0, .7, .9], [.7, 0, .8], [.9, .8, 0]])  # d12, d23, d13 (illustrative, hand-computable)


# ------------------------------------------ weights / basic math ------------------------------------------
def test_weights_values_and_sum():
    w = cluster_weights(FIG6_LABELS)
    assert np.allclose(w, [0.5, 0.375, 0.125]) and np.isclose(w.sum(), 1.0)


def test_two_cluster_hand_computed():
    labels = [0, 0, 0, 1]
    D = block_D(labels, np.array([[0, .6], [.6, 0]]))
    assert vse_dispersion(labels, D, "ordered") == pytest.approx(2 * .75 * .25 * .6)     # 0.225
    assert vse_dispersion(labels, D, "unordered") == pytest.approx(.75 * .25 * .6)       # 0.1125


def test_three_cluster_hand_computed_fig6_sizes():
    D = block_D(FIG6_LABELS, FIG6_P)
    unordered = .5 * .375 * .7 + .375 * .125 * .8 + .5 * .125 * .9                        # 0.225
    assert vse_dispersion(FIG6_LABELS, D, "unordered") == pytest.approx(unordered)
    assert vse_dispersion(FIG6_LABELS, D, "ordered") == pytest.approx(2 * unordered)      # 0.45


def test_cluster_entropy_and_majority_weight():
    res = vse_result(FIG6_LABELS, block_D(FIG6_LABELS, FIG6_P))
    w = np.array([0.5, 0.375, 0.125])
    assert res.cluster_entropy == pytest.approx(-(w * np.log(w)).sum())
    assert res.majority_weight == pytest.approx(0.5)
    assert res.n_samples == 8 and res.n_dropped == 0


# --------------------------------------- the factor-of-2 ambiguity ---------------------------------------
def test_ordered_is_twice_unordered_when_unnormalized():
    D = block_D(FIG6_LABELS, FIG6_P)
    assert vse_dispersion(FIG6_LABELS, D, "ordered") == pytest.approx(
        2 * vse_dispersion(FIG6_LABELS, D, "unordered"))


def test_normalization_cancels_pair_mode():
    D = block_D(FIG6_LABELS, FIG6_P)
    a = vse_dispersion(FIG6_LABELS, D, "ordered", normalize=True)
    b = vse_dispersion(FIG6_LABELS, D, "unordered", normalize=True)
    assert a == pytest.approx(b)
    w = np.array([.5, .375, .125])
    assert a == pytest.approx(0.45 / (1 - (w ** 2).sum()))                               # weighted mean distance


def test_k2_normalization_collapses_weights():
    """normalize=True must be rejected as a default: for K=2 it returns d12 for EVERY split."""
    d12 = 0.85
    P = np.array([[0, d12], [d12, 0]])
    labels_9_1 = [0] * 9 + [1] * 1
    labels_5_5 = [0] * 5 + [1] * 5
    D_9_1, D_5_5 = block_D(labels_9_1, P), block_D(labels_5_5, P)

    # unnormalized distinguishes them (that is the whole point of mass-weighting)
    assert vse_dispersion(labels_9_1, D_9_1) == pytest.approx(2 * .9 * .1 * d12)
    assert vse_dispersion(labels_5_5, D_5_5) == pytest.approx(2 * .5 * .5 * d12)

    # normalized collapses both to d12 (the trap)
    assert vse_dispersion(labels_9_1, D_9_1, normalize=True) == pytest.approx(d12)
    assert vse_dispersion(labels_5_5, D_5_5, normalize=True) == pytest.approx(d12)


def test_wii_printed_value_feasibility():
    """Printed Wii VSE = 0.638 (from the thesis author's reading; sizes 2/4/4, M=10).
    Feasibility argument, NOT independent verification: with d in [0,1] the raw unordered sum
    cannot exceed 0.32, so 0.638 is reachable only by the ordered sum (max 0.64)."""
    labels = [0] * 2 + [1] * 4 + [2] * 4
    assert np.allclose(cluster_weights(labels), [.2, .4, .4])
    D_all_ones = block_D(labels, 1.0 - np.eye(3))                                        # d = 1 everywhere
    unordered_max = vse_dispersion(labels, D_all_ones, "unordered")
    ordered_max = vse_dispersion(labels, D_all_ones, "ordered")
    assert unordered_max == pytest.approx(0.32) and unordered_max < 0.638
    assert ordered_max == pytest.approx(0.64) and ordered_max >= 0.638
    d_bar = 0.638 / 0.64                                                                  # implied mean d ~ 0.9969
    D_bar = block_D(labels, d_bar * (1.0 - np.eye(3)))
    assert vse_dispersion(labels, D_bar, "ordered") == pytest.approx(0.638, abs=1e-9)


# NOTE: the paper prints no prototype-distance matrix (Fig. 7/9 show only the answer strings + VSE 0.638),
# so an exact Wii test can only be built at the SIGNALS layer from real DeBERTa distances on the printed
# strings (gates: cluster sizes 2/4/4 -> VSE near 0.638; elephants 0.069 as a second anchor). There is
# deliberately no permanently-skipped test here.


# ------------------------------------------- medoid / prototype -------------------------------------------
def test_medoid_basic_and_tie_break():
    assert medoid(np.array([[0, .1, .4], [.1, 0, .2], [.4, .2, 0]])) == 1
    assert medoid(np.array([[0, .5], [.5, 0]])) == 0                # tie -> smallest index
    assert medoid(np.zeros((1, 1))) == 0


def test_medoid_candidates_lists_all_ties():
    assert list(medoid_candidates(np.array([[0, .5], [.5, 0]]))) == [0, 1]
    assert list(medoid_candidates(np.array([[0, .1, .4], [.1, 0, .2], [.4, .2, 0]]))) == [1]


def test_prototype_distance_uses_the_medoid():
    D = np.zeros((4, 4))
    D[0, 1] = D[1, 0] = .1; D[0, 2] = D[2, 0] = .4; D[1, 2] = D[2, 1] = .2     # cluster A={0,1,2}, medoid 1
    D[0, 3] = D[3, 0] = .9; D[1, 3] = D[3, 1] = .5; D[2, 3] = D[3, 2] = .7     # cluster B={3}
    res = vse_result([0, 0, 0, 1], D)
    assert list(res.prototypes) == [1, 3]
    assert res.dispersion == pytest.approx(2 * .75 * .25 * .5)                  # 0.1875, not mean-cross 0.2625


def _tie_case():
    """Cluster A = {0,1} (always a medoid tie), cluster B = {2}; cross distances differ by member."""
    D = np.zeros((3, 3))
    D[0, 1] = D[1, 0] = .2; D[0, 2] = D[2, 0] = .4; D[1, 2] = D[2, 1] = .8
    return np.array([0, 0, 1]), D


def test_tie_break_mean_is_order_independent_but_first_is_not():
    labels, D = _tie_case()
    swap = np.array([1, 0, 2])
    mean_a = vse_dispersion(labels, D, tie_break="mean")
    mean_b = vse_dispersion(labels[swap], D[np.ix_(swap, swap)], tie_break="mean")
    assert mean_a == pytest.approx(mean_b) == pytest.approx(2 * (2 / 3) * (1 / 3) * 0.6)  # mean of .4 and .8
    first_a = vse_dispersion(labels, D, tie_break="first")
    first_b = vse_dispersion(labels[swap], D[np.ix_(swap, swap)], tie_break="first")
    assert first_a != pytest.approx(first_b)                                              # naive argmin is order-dependent
    with pytest.raises(ValueError):
        vse_dispersion(labels, D, tie_break="random")


# ------------------------------------------------ edge cases ------------------------------------------------
def test_single_cluster_and_single_sample_are_zero():
    assert vse_dispersion([3, 3, 3], np.zeros((3, 3))) == 0.0
    assert vse_dispersion([3, 3, 3], np.zeros((3, 3)), normalize=True) == 0.0
    assert vse_dispersion([0], np.zeros((1, 1)), normalize=True) == 0.0
    res = vse_result([3, 3, 3], np.zeros((3, 3)))
    assert res.n_clusters == 1 and res.cluster_entropy == 0.0 and res.majority_weight == 1.0


def test_all_singletons_hits_upper_bound():
    m = 10
    D = 1.0 - np.eye(m)
    assert vse_dispersion(np.arange(m), D) == pytest.approx(1 - 1 / m)                    # 0.9
    assert vse_dispersion(np.arange(m), D, normalize=True) == pytest.approx(1.0)


def test_label_names_are_arbitrary():
    D = block_D([0, 0, 1, 1, 1], np.array([[0, .8], [.8, 0]]))
    assert vse_dispersion([5, 5, 9, 9, 9], D) == pytest.approx(vse_dispersion([0, 0, 1, 1, 1], D))
    assert vse_dispersion(["a", "a", "z", "z", "z"], D) == pytest.approx(vse_dispersion([0, 0, 1, 1, 1], D))


def test_permutation_invariance():
    rng = np.random.default_rng(0)
    m = 10
    A = rng.uniform(.05, 1.0, (m, m)); D = (A + A.T) / 2; np.fill_diagonal(D, 0)         # distinct values -> no ties
    labels = np.array([0, 0, 0, 1, 1, 1, 1, 2, 2, 3])
    base = vse_dispersion(labels, D)
    for _ in range(5):
        p = rng.permutation(m)
        assert vse_dispersion(labels[p], D[np.ix_(p, p)]) == pytest.approx(base)


def test_deterministic():
    D = block_D(FIG6_LABELS, FIG6_P)
    assert vse_dispersion(FIG6_LABELS, D) == vse_dispersion(FIG6_LABELS, D)


def test_bad_inputs_raise():
    good = np.array([[0, .5], [.5, 0]])
    with pytest.raises(ValueError):
        vse_dispersion([0, 1], np.array([[0, .2], [.8, 0]]))        # asymmetric
    with pytest.raises(ValueError):
        vse_dispersion([0, 1], np.array([[0, np.nan], [np.nan, 0]]))
    with pytest.raises(ValueError):
        vse_dispersion([0, 1], np.array([[.1, .5], [.5, 0]]))       # non-zero diagonal
    with pytest.raises(ValueError):
        vse_dispersion([0, 1], np.array([[0, -.5], [-.5, 0]]))      # negative
    with pytest.raises(ValueError):
        vse_dispersion([0, 1, 1], good)                             # size mismatch
    with pytest.raises(ValueError):
        vse_dispersion([0, 1], good, pair_mode="both")
    with pytest.raises(ValueError):
        vse_dispersion([], good)


def test_symmetrize_flag_uses_mean():
    asym = np.array([[0, .2], [.8, 0]])
    assert vse_dispersion([0, 1], asym, symmetrize=True) == pytest.approx(
        vse_dispersion([0, 1], np.array([[0, .5], [.5, 0]])))
    assert np.allclose(check_distance_matrix(asym, symmetrize=True), [[0, .5], [.5, 0]])


# --------------------------------------- distance + clustering helpers ---------------------------------------
def test_nli_to_distance_modes():
    P = np.array([[1.0, 0.9, 0.0], [0.1, 1.0, 0.0], [0.0, 0.0, 1.0]])
    dmean, dmin, dmax = (nli_to_distance(P, m) for m in ("mean", "min", "max"))
    for D in (dmean, dmin, dmax):
        assert np.allclose(D, D.T) and np.allclose(np.diag(D), 0)
    assert dmean[0, 1] == pytest.approx(0.5) and dmin[0, 1] == pytest.approx(0.9) and dmax[0, 1] == pytest.approx(0.1)
    assert (dmin >= dmean - 1e-12).all() and (dmean >= dmax - 1e-12).all()
    with pytest.raises(ValueError):
        nli_to_distance(P, "median")


def test_hac_labels_basic_and_degenerate():
    D = block_D([0, 0, 1, 1, 1], np.array([[0, .9], [.9, 0]]), intra=0.05)
    lab = hac_labels(D)
    assert lab[0] == lab[1] and lab[2] == lab[3] == lab[4] and lab[0] != lab[2]
    assert len(set(hac_labels(1.0 - np.eye(6)))) == 6                       # all far apart -> all singletons
    assert len(set(hac_labels(np.zeros((6, 6))))) == 1                      # all identical -> one cluster
    assert list(hac_labels(np.zeros((1, 1)))) == [0]
    assert len(set(hac_labels(1.0 - np.eye(6), cut=1.0))) == 1              # cut at the max distance merges all
    with pytest.raises(ValueError):
        hac_labels(D, linkage="ward")


# ---------------------------------------------- wrapper ----------------------------------------------
def _fake_dist(answers):
    return np.array([[0.0 if a == b else 1.0 for b in answers] for a in answers])


def test_wrapper_matches_hand_value():
    res = vse_uncertainty(["a", "a", "b", "b", "b", "c"], _fake_dist)
    assert res.n_clusters == 3 and res.n_samples == 6 and res.n_dropped == 0
    assert res.dispersion == pytest.approx(1 - (1 / 9 + 1 / 4 + 1 / 36))      # 22/36


def test_wrapper_accepts_custom_cluster_fn():
    answers = ["a", "b", "c", "c"]

    def cluster_fn(D):
        return np.array([0, 1, 2, 2])

    res = vse_uncertainty(answers, _fake_dist, cluster_fn)
    assert res.n_clusters == 3
    assert np.allclose(res.weights, [0.25, 0.25, 0.5])
    assert res.prototypes.shape == (3,) and res.dispersion > 0


def test_wrapper_all_identical_is_zero():
    assert vse_uncertainty(["x"] * 10, _fake_dist).dispersion == 0.0


def test_wrapper_drops_empty_and_nan_below_min_valid():
    res = vse_uncertainty(["a", "", "  ", "b"], _fake_dist)
    assert res.n_dropped == 2 and res.n_samples == 2 and res.dispersion == pytest.approx(0.5)
    bad = vse_uncertainty(["a", "", None, ""], _fake_dist)
    assert np.isnan(bad.dispersion) and bad.n_clusters == 0


# ------------------------------------ regression tests for review fixes ------------------------------------
def test_wrapper_symmetrize_reaches_clustering():
    """symmetrize=True must be applied BEFORE hac_labels, not only inside vse_result (used to raise)."""
    def asym(ans):
        return np.array([[0, .2, .9], [.8, 0, .9], [.9, .9, 0]])
    res = vse_uncertainty(["a", "b", "c"], asym, symmetrize=True)
    assert res.n_clusters == 2 and np.isfinite(res.dispersion)      # symmetrized d(a,b)=0.5 <= cut 0.5 -> a,b merge
    with pytest.raises(ValueError):
        vse_uncertainty(["a", "b", "c"], asym)                      # strict by default


def test_result_is_hashable_and_comparable():
    r1 = vse_result([0, 0, 1], block_D([0, 0, 1], np.array([[0, .5], [.5, 0]])))
    r2 = vse_result([0, 0, 1], block_D([0, 0, 1], np.array([[0, .5], [.5, 0]])))
    assert hash(r1) is not None and (r1 == r1) and (r1 != r2)       # identity semantics, no array-truth error


def test_n_tied_flags_ties_and_entropy_is_positive_zero():
    labels, D = _tie_case()
    assert list(vse_result(labels, D).n_tied) == [2, 1]            # cluster {0,1} ties, {2} does not
    res = vse_result([3, 3, 3], np.zeros((3, 3)))
    assert np.copysign(1.0, res.cluster_entropy) == 1.0            # +0.0, not -0.0


def test_as_labels_rejects_non_finite_float_labels():
    with pytest.raises(ValueError):
        vse_dispersion([0.0, np.nan, 1.0], np.zeros((3, 3)))
    with pytest.raises(ValueError):
        vse_dispersion([0.0, np.inf, 1.0], np.zeros((3, 3)))


def test_tie_mean_is_permutation_invariant():
    rng = np.random.default_rng(1)
    for _ in range(50):
        pts = rng.integers(0, 4, (10, 2)).astype(float)             # integer grid -> many exact ties
        D = np.linalg.norm(pts[:, None] - pts[None], axis=-1); D = D / D.max()
        labels = rng.integers(0, 4, 10)
        p = rng.permutation(10)
        assert vse_dispersion(labels, D) == pytest.approx(vse_dispersion(labels[p], D[np.ix_(p, p)]))


def test_tie_mean_equals_brute_force_expectation():
    """tie_break="mean" must equal the explicit average over every tied-medoid prototype combination."""
    rng = np.random.default_rng(3)
    for _ in range(100):
        pts = rng.integers(0, 4, (10, 2)).astype(float)             # integer grid -> many exact ties
        D = np.linalg.norm(pts[:, None] - pts[None], axis=-1); D = D / D.max()
        lab = np.unique(rng.integers(0, 4, 10), return_inverse=True)[1]
        K = int(lab.max()) + 1
        w = np.bincount(lab) / 10
        cand = []
        for c in range(K):
            mem = np.flatnonzero(lab == c)
            s = D[np.ix_(mem, mem)].sum(1)
            cand.append(mem[s <= s.min() + 1e-12])
        exp = np.mean([sum(w[a] * w[b] * D[cb[a], cb[b]] for a in range(K) for b in range(K) if a != b)
                       for cb in itertools.product(*cand)])
        assert vse_dispersion(lab, D) == pytest.approx(exp)


def test_subatol_asymmetry_still_yields_medoid_tie():
    """5e-7 jitter <= SYM_ATOL (1e-6) must not break the mandatory 2-member medoid tie (TIE_ATOL is 1e-12)."""
    D = np.array([[0.0, 0.2 + 5e-7, 0.4], [0.2, 0.0, 0.8], [0.4, 0.8, 0.0]])
    res = vse_result([0, 0, 1], D)
    assert int(res.n_tied[0]) == 2                                   # was 1 before the always-symmetrize fix
    assert res.dispersion == pytest.approx(2 * (2 / 3) * (1 / 3) * 0.6)   # 0.2667, not 0.3556


def test_as_labels_rejects_object_arrays_with_none_or_nan():
    with pytest.raises(ValueError):
        vse_dispersion(np.array([0, None, 1], dtype=object), np.zeros((3, 3)))
    with pytest.raises(ValueError):
        vse_dispersion(np.array([0, np.nan], dtype=object), np.zeros((2, 2)))
    with pytest.raises(ValueError):                                  # np.float32('nan') inside an object array
        vse_dispersion(np.array([0, np.float32("nan")], dtype=object), np.zeros((2, 2)))


def test_min_valid_below_two_raises():
    with pytest.raises(ValueError):
        vse_uncertainty(["a", "b"], _fake_dist, min_valid=1)


def test_printed_high_uncertainty_values_refute_unordered_partition_free():
    """Partition-free bound: for ANY M=10 partition with d in [0,1] the UNNORMALIZED unordered sum
    <= (1-1/M)/2 = 0.45, while the ordered sum can reach 1-1/M = 0.90. The paper prints VSE 0.638 (Wii),
    0.696 (actress), 0.536 (zebra) -- all above the computed unordered ceiling, so they are reachable only
    by the ordered sum, WITHOUT assuming any clustering. (Says nothing about normalized variants, whose
    range differs.) Assumes M=10 and d in [0,1] for all three examples."""
    m, D = 10, 1.0 - np.eye(10)
    unordered_ceiling = vse_dispersion(np.arange(m), D, "unordered")
    ordered_ceiling = vse_dispersion(np.arange(m), D, "ordered")
    assert unordered_ceiling == pytest.approx((1 - 1 / m) / 2)      # 0.45
    assert ordered_ceiling == pytest.approx(1 - 1 / m)             # 0.90
    assert all(unordered_ceiling < printed <= ordered_ceiling for printed in (0.638, 0.696, 0.536))
