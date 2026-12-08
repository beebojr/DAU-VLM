"""
vse.py - Visual Semantic Entropy (VSE) dispersion aggregation. Pure math, no model.

Reference: arXiv:2606.31407v1 (cite the arXiv ID only; venue unverified).
This is OUR reimplementation from the paper, not the authors' code (their repo is a
README-only stub). Do NOT describe it as "paper-verbatim"; the split below is what a
committee should see.

PAPER-SPECIFIED (cite, do not change)
  - cluster weight        w_k = |c_k| / M
  - medoid prototype      p_k = argmin_{a in c_k} sum_{a' in c_k} d(a, a')   (Alg. 1 / Eq. 7)
  - dispersion            u = sum_{k != k'} w_k w_k' d(p_k, p_k')            (Eq. 8, Alg. 1 line 11)
    The paper's prose calls this "the expected distance between two independently drawn
    prototypes" (d(p_k, p_k) = 0, so the k = k' terms vanish) -- i.e. the ORDERED sum.
  - DeBERTa-v2-xlarge-mnli as the semantic distance; hierarchical clustering.

OUR CHOICES (defaults justified in the design note; every choice THIS module makes is a parameter)
  - pair_mode="ordered", normalize=False  -- the ordered sum is Eq. 8 verbatim; NOT normalizing
    keeps the cluster-mass weighting the paper relies on ("high only when multiple HIGH-MASS
    prototypes disagree"). Normalizing by pair mass destroys that: for K=2 it collapses to
    d(p1, p2) for every split, so a near-unanimous 9/1 and a maximal 5/5 score identically.
  - tie_break="mean": an exact medoid tie (always the case for a 2-member cluster) is resolved by
    averaging the prototype distance over all tied candidates, so the score does not depend on the
    arbitrary order of the M samples. "first" reproduces a naive argmin. (Paper is silent -> our choice.)
  - NLI -> distance ("mean"), linkage ("average"), cut (0.5); dropping empty samples; min_valid=2,
    returning NaN below it (never a silent 0, so failed sampling is visible to the caller).
  - cluster_entropy and majority_weight are free diagnostics over the cluster weights (cluster-assignment
    entropy and max weight). This is NOT the paper's SE baseline, which we compute separately from the
    fixed-image answers in the signals layer.

Open choices decided UPSTREAM in the signals layer (not parameters of this module):
  - question in the NLI input (the no-question variant is a free offline sensitivity check),
  - noise before vs after image resize (before/after the processor).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np
from scipy.cluster.hierarchy import fcluster
from scipy.cluster.hierarchy import linkage as _scipy_linkage
from scipy.spatial.distance import squareform

__all__ = [
    "VSEResult",
    "medoid",
    "medoid_candidates",
    "cluster_weights",
    "check_distance_matrix",
    "vse_result",
    "vse_dispersion",
    "nli_to_distance",
    "hac_labels",
    "vse_uncertainty",
]

PAIR_MODES = ("ordered", "unordered")
TIE_BREAKS = ("mean", "first")
NLI_MODES = ("mean", "min", "max")
LINKAGES = ("single", "complete", "average", "weighted")  # ward/centroid/median need Euclidean input
SYM_ATOL = 1e-6
TIE_ATOL = 1e-12


@dataclass(frozen=True, eq=False)   # eq=False: array fields make the generated __eq__/__hash__ unusable
class VSEResult:
    dispersion: float
    weights: np.ndarray            # (K,) cluster masses w_k, sum to 1, ordered by relabelled cluster id
    prototypes: np.ndarray         # (K,) first tied medoid per cluster: a REPRESENTATIVE only (not canonical under ties)
    n_clusters: int
    labels: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))  # 0-based, contiguous
    n_tied: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))  # (K,) medoid candidates per cluster; >1 means a tie
    cluster_entropy: float = 0.0  # -sum_k w_k log w_k over the SAME clusters (diagnostic, not the paper's SE baseline)
    majority_weight: float = 0.0   # max_k w_k
    pair_mode: str = "ordered"
    normalize: bool = False
    tie_break: str = "mean"
    n_samples: int = 0             # samples actually clustered
    n_dropped: int = 0             # empty / invalid samples removed by the wrapper


def _as_labels(labels) -> np.ndarray:
    """Relabel arbitrary cluster names to contiguous 0..K-1 (np.unique order)."""
    arr = np.asarray(labels)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("labels must be a non-empty 1-D array")
    if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
        raise ValueError("labels contains NaN or inf")   # else np.unique would map NaN to a valid cluster id
    if arr.dtype == object and any(x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x)) for x in arr):
        raise ValueError("labels contains None or non-finite values")   # object arrays bypass the float check
    _, inv = np.unique(arr, return_inverse=True)
    return np.asarray(inv, dtype=np.int64).reshape(-1)


def check_distance_matrix(D, m: Optional[int] = None, symmetrize: bool = False,
                          atol: float = SYM_ATOL) -> np.ndarray:
    """Validate a pairwise distance matrix; return a clean float64 copy.

    Raises on non-square / wrong size / non-finite / negative / non-zero diagonal / asymmetric,
    unless symmetrize=True (then asymmetry is replaced by the mean of D and D.T).
    The returned matrix is ALWAYS exactly symmetric: sub-`atol` asymmetry is averaged out too, so
    row sums are consistent (otherwise float jitter <= SYM_ATOL would break the tie test in
    `medoid_candidates`, whose TIE_ATOL is 6 orders of magnitude smaller).
    """
    D = np.array(D, dtype=np.float64, copy=True)
    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        raise ValueError(f"D must be square, got shape {D.shape}")
    if m is not None and D.shape[0] != m:
        raise ValueError(f"D is {D.shape[0]}x{D.shape[0]} but there are {m} labels")
    if not np.isfinite(D).all():
        raise ValueError("D contains NaN or inf")
    if (D < -atol).any():
        raise ValueError("D contains negative distances")
    if np.abs(np.diag(D)).max(initial=0.0) > atol:
        raise ValueError("D must have a zero diagonal")
    if np.abs(D - D.T).max(initial=0.0) > atol and not symmetrize:
        raise ValueError("D is asymmetric; symmetrize in the distance layer or pass symmetrize=True")
    D = 0.5 * (D + D.T)   # exact symmetry (bit-for-bit), incl. sub-atol jitter
    np.fill_diagonal(D, 0.0)
    return np.clip(D, 0.0, None)


def medoid(dist_within_cluster) -> int:
    """Local index of the member minimising total distance to its cluster-mates.
    Ties (within TIE_ATOL) -> smallest index (deterministic)."""
    return int(medoid_candidates(dist_within_cluster)[0])


def medoid_candidates(dist_within_cluster) -> np.ndarray:
    """All local indices tied (within TIE_ATOL) for the medoid, ascending."""
    D = np.asarray(dist_within_cluster, dtype=np.float64)
    if D.ndim != 2 or D.shape[0] != D.shape[1] or D.shape[0] == 0:
        raise ValueError("dist_within_cluster must be a non-empty square matrix")
    sums = D.sum(axis=1)
    return np.flatnonzero(sums <= sums.min() + TIE_ATOL)


def cluster_weights(labels) -> np.ndarray:
    """w_k = |c_k| / M, ordered by relabelled cluster id. Always sums to 1
    (M = len(labels); invalid samples are dropped upstream)."""
    lab = _as_labels(labels)
    return np.bincount(lab) / lab.size


def vse_result(labels, D, pair_mode: str = "ordered", normalize: bool = False,
               symmetrize: bool = False, tie_break: str = "mean") -> VSEResult:
    """Mass-weighted medoid-prototype dispersion (Eq. 8) with full diagnostics.

    pair_mode : "ordered"   = sum over k != k'  (Alg. 1 line 11 / Eq. 8)     <- default
                "unordered" = sum over k < k'   (exactly half when D is symmetric; Fig. 6 style)
    normalize : False = raw Eq. 8 (range [0, 1 - sum w^2] for d in [0, 1])  <- default
                True  = divide by the pair mass -> weighted MEAN prototype distance (mode-independent).
                        WARNING: for K=2 this cancels the weights (9/1 == 5/5); kept only for ablation.
    tie_break : "mean"  = average the prototype distance over all tied medoids (order-independent) <- default
                "first" = smallest sample index among ties (naive argmin; depends on sample order).
    `prototypes` always reports the first tied medoid as a representative.
    """
    if pair_mode not in PAIR_MODES:
        raise ValueError(f"pair_mode must be one of {PAIR_MODES}, got {pair_mode!r}")
    if tie_break not in TIE_BREAKS:
        raise ValueError(f"tie_break must be one of {TIE_BREAKS}, got {tie_break!r}")
    lab = _as_labels(labels)
    m = lab.size
    D = check_distance_matrix(D, m, symmetrize=symmetrize)
    k = int(lab.max()) + 1
    w = np.bincount(lab, minlength=k) / m
    se = float(-np.sum(np.where(w > 0, w * np.log(w), 0.0))) + 0.0   # + 0.0 turns -0.0 into 0.0
    maj = float(w.max())

    protos = np.empty(k, dtype=np.int64)
    cands, n_tied = [], []
    for c in range(k):
        members = np.flatnonzero(lab == c)
        tied = members[medoid_candidates(D[np.ix_(members, members)])]
        protos[c] = tied[0]
        n_tied.append(len(tied))
        cands.append(tied if tie_break == "mean" else tied[:1])

    common = dict(labels=lab, n_tied=np.asarray(n_tied, dtype=np.int64), cluster_entropy=se, majority_weight=maj,
                  pair_mode=pair_mode, normalize=normalize, tie_break=tie_break, n_samples=m)
    if k == 1:
        return VSEResult(0.0, w, protos, 1, **common)

    P = np.zeros((k, k))
    for a in range(k):
        for b in range(k):
            if a != b:
                P[a, b] = D[np.ix_(cands[a], cands[b])].mean()
    pair_w = np.outer(w, w)
    np.fill_diagonal(pair_w, 0.0)                       # k != k'
    total, mass = float((pair_w * P).sum()), float(pair_w.sum())
    if pair_mode == "unordered":
        total, mass = total / 2.0, mass / 2.0           # D symmetric -> exactly half
    if normalize:
        total = total / mass if mass > 0.0 else 0.0     # single cluster -> 0 by definition
    return VSEResult(total, w, protos, k, **common)


def vse_dispersion(labels, D, pair_mode: str = "ordered", normalize: bool = False,
                   symmetrize: bool = False, tie_break: str = "mean") -> float:
    """Float-returning convenience over vse_result."""
    return vse_result(labels, D, pair_mode, normalize, symmetrize, tie_break).dispersion


# ---------------------------- distance / clustering helpers (OUR CHOICES) ----------------------------

def nli_to_distance(p_ent, mode: str = "mean") -> np.ndarray:
    """Build a symmetric distance matrix from NLI entailment probabilities.

    p_ent[i, j] = P(answer_i entails answer_j). The raw one-directional "1 - p_ent" is
    asymmetric, so a symmetrisation is mandatory:
        "mean": d = 1 - (P + P^T)/2   graded, tolerant of hypernym asymmetry      <- default
        "min" : d = 1 - min(P, P^T)   strict bidirectional-equivalence (more clusters)
        "max" : d = 1 - max(P, P^T)   lenient (fewer clusters)
    """
    if mode not in NLI_MODES:
        raise ValueError(f"mode must be one of {NLI_MODES}, got {mode!r}")
    P = np.asarray(p_ent, dtype=np.float64)
    if P.ndim != 2 or P.shape[0] != P.shape[1] or not np.isfinite(P).all():
        raise ValueError("p_ent must be a finite square matrix")
    P = np.clip(P, 0.0, 1.0)
    S = {"mean": 0.5 * (P + P.T), "min": np.minimum(P, P.T), "max": np.maximum(P, P.T)}[mode]
    D = 1.0 - S
    np.fill_diagonal(D, 0.0)
    return D


def hac_labels(D, linkage: str = "average", cut: float = 0.5) -> np.ndarray:
    """Hierarchical clustering with a distance cut (merge while cophenetic distance <= cut).

    Degenerate cases: M == 1 or all distances ~ 0 -> one cluster. All distances above `cut` ->
    all singletons (legitimate maximal disagreement, not an error). Returns 0-based contiguous ids.
    """
    if linkage not in LINKAGES:
        raise ValueError(f"linkage must be one of {LINKAGES} (ward/centroid/median need Euclidean input)")
    D = check_distance_matrix(D)
    m = D.shape[0]
    if m == 1 or D.max() <= TIE_ATOL:
        return np.zeros(m, dtype=np.int64)
    Z = _scipy_linkage(squareform(D, checks=False), method=linkage)
    return _as_labels(fcluster(Z, t=cut + 1e-9, criterion="distance"))


# ----------------------------------------- pipeline wrapper -----------------------------------------

def vse_uncertainty(
    answers: Sequence[str],
    dist_fn: Callable[[list], np.ndarray],
    cluster_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    *,
    pair_mode: str = "ordered",
    normalize: bool = False,
    symmetrize: bool = False,
    tie_break: str = "mean",
    min_valid: int = 2,
) -> VSEResult:
    """answers -> VSEResult. `dist_fn(answers) -> (M, M) distance matrix` is injected.
    Empty / non-string samples are dropped (counted in n_dropped). If fewer than `min_valid`
    samples remain the dispersion is NaN (never a silent 0), so failed sampling is explicit.
    `symmetrize=True` validates/symmetrizes the matrix ONCE, before clustering, so it also reaches
    `hac_labels` (not only `vse_result`). `cluster_fn` defaults to `hac_labels` (average, cut 0.5)."""
    if pair_mode not in PAIR_MODES:
        raise ValueError(f"pair_mode must be one of {PAIR_MODES}, got {pair_mode!r}")
    if tie_break not in TIE_BREAKS:
        raise ValueError(f"tie_break must be one of {TIE_BREAKS}, got {tie_break!r}")
    if min_valid < 2:
        raise ValueError("min_valid must be >= 2 (dispersion is undefined for fewer than 2 samples)")
    clean = [a for a in answers if isinstance(a, str) and a.strip()]
    dropped = len(answers) - len(clean)
    if len(clean) < min_valid:
        return VSEResult(float("nan"), np.array([]), np.array([], dtype=np.int64), 0,
                         labels=np.array([], dtype=np.int64), cluster_entropy=float("nan"),
                         majority_weight=float("nan"), pair_mode=pair_mode, normalize=normalize,
                         tie_break=tie_break, n_samples=len(clean), n_dropped=dropped)
    D = check_distance_matrix(dist_fn(clean), len(clean), symmetrize=symmetrize)  # clean/symmetrize BEFORE clustering
    labels = (cluster_fn or hac_labels)(D)
    res = vse_result(labels, D, pair_mode, normalize, False, tie_break)
    return dataclasses.replace(res, n_samples=len(clean), n_dropped=dropped)
