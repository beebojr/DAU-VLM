"""CPU signals layer (torch-free): normalizer, configs, logits->signals, SE baseline, gate."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from dataclasses import asdict, dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import roc_auc_score

from vse import cluster_weights, hac_labels, nli_to_distance, vse_uncertainty

NORMALIZER_VERSION = "norm-v1"
ANCHORS_TRANSCRIBED = True    # set True after transcribing the Fig. 7 anchors from the VSE PDF
# Verbatim NLI input templates (spec §12). Each formats ONE side; `with_q` prefixes the question.
# Dumped into the cache sidecar so the cache is self-describing (spec §8).
NLI_TEMPLATES = {"with_q": "{question} {answer}", "no_q": "{answer}"}


def normalize_answer(s) -> str:
    if not isinstance(s, str):
        return ""
    t = s.strip().lower()
    if t.endswith("."):
        t = t[:-1]
    return t.strip()


def py_scalar(v):
    """numpy scalar -> Python native (JSON/parquet/CSV friendly); anything else unchanged."""
    return v.item() if isinstance(v, np.generic) else v


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"object of type {type(o).__name__} is not JSON serializable")


def canonical_hash(obj) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_json_default)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class NLIConfig:
    model_id: str = "microsoft/deberta-v2-xlarge-mnli"
    revision: str = "main"
    dtype: str = "float16"
    template_id: str = "v1"
    max_length: int = 128
    batch_size: int = 128

    def nli_hash(self) -> str:
        return canonical_hash({**asdict(self), "normalizer_version": NORMALIZER_VERSION,
                               "templates": NLI_TEMPLATES})


@dataclass(frozen=True)
class ClusterConfig:
    question_variant: str = "with_q"
    nli_mode: str = "mean"
    linkage: str = "average"
    cut: float = 0.5
    pair_mode: str = "ordered"
    normalize: bool = False
    tie_break: str = "mean"
    min_valid: int = 8

    def row_hash(self, nli_hash: str) -> str:
        return canonical_hash({"nli_hash": nli_hash, **asdict(self)})


PRIMARY_CLUSTER_CONFIG = ClusterConfig()


# ---------------------------- logits -> probabilities / adjacency ----------------------------

def convert_logits_to_pent(logits, entail_idx: int) -> np.ndarray:
    L = np.asarray(logits, dtype=np.float64)
    if L.ndim != 3 or L.shape[0] != L.shape[1]:
        raise ValueError(f"logits must be UxUx3, got shape {L.shape}")
    m = L - L.max(axis=2, keepdims=True)
    p = np.exp(m)
    p = p / p.sum(axis=2, keepdims=True)
    P = np.ascontiguousarray(p[:, :, entail_idx])
    np.fill_diagonal(P, 1.0)
    return P


def argmax_entail_adjacency(logits, entail_idx: int) -> np.ndarray:
    L = np.asarray(logits)
    arg = L.argmax(axis=2)
    adj = np.ascontiguousarray((arg == entail_idx) & (arg.T == entail_idx))
    np.fill_diagonal(adj, True)
    return adj


def expand_to_mm(p_uniq: np.ndarray, idx_valid) -> np.ndarray:
    idx = np.asarray(idx_valid, dtype=np.int64)
    if idx.size and (idx.min() < 0 or idx.max() >= p_uniq.shape[0]):
        raise ValueError("idx_valid out of range for p_uniq")
    return p_uniq[np.ix_(idx, idx)]


# ---------------------------- signal realization (order-independent) ----------------------------

def realize_signal(raw_answers, idxmap, logits, question_variant, cluster_cfg, entail_idx) -> dict:
    """Cached logits -> one signal dict. Depends on the answer multiset only.

    `question_variant` documents which template's logits the caller must pass; it is not
    re-derived here (the variant is already baked into the cached logits).
    """
    raw = list(raw_answers)
    norm = np.array([normalize_answer(a) for a in raw])
    valid = norm != ""
    n_valid = int(valid.sum())
    n_dropped = len(raw) - n_valid

    if n_valid < cluster_cfg.min_valid:
        return {"u": float("nan"), "n_valid": n_valid, "n_dropped": n_dropped, "n_samples": n_valid,
                "labels": np.array([], dtype=np.int64), "n_clusters": 0, "cluster_entropy": float("nan")}

    idx_valid = np.asarray(idxmap, dtype=np.int64)[valid]
    P_uniq = convert_logits_to_pent(logits, entail_idx)
    P_mm = expand_to_mm(P_uniq, idx_valid)

    norm_valid = norm[valid]
    perm = np.argsort(norm_valid, kind="stable")
    P_sorted = P_mm[np.ix_(perm, perm)]
    ans_sorted = [raw[i] for i in np.flatnonzero(valid)[perm]]

    D = nli_to_distance(P_sorted, mode=cluster_cfg.nli_mode)
    res = vse_uncertainty(
        ans_sorted, lambda _c: D,
        cluster_fn=lambda Dm: hac_labels(Dm, cluster_cfg.linkage, cluster_cfg.cut),
        pair_mode=cluster_cfg.pair_mode, normalize=cluster_cfg.normalize,
        tie_break=cluster_cfg.tie_break, min_valid=cluster_cfg.min_valid,
    )
    res = dataclasses.replace(res, n_samples=n_valid, n_dropped=n_dropped)
    return {"u": float(res.dispersion), "n_valid": n_valid, "n_dropped": n_dropped,
            "n_samples": res.n_samples, "labels": res.labels,
            "n_clusters": int(res.n_clusters), "cluster_entropy": float(res.cluster_entropy)}


# ---------------------------- SE baseline (strict argmax) + tau=0.5 variant ----------------------------

def _entropy_from_labels(labels) -> float:
    w = cluster_weights(labels)
    return float(-np.sum(np.where(w > 0, w * np.log(w), 0.0))) + 0.0


def _valid_slice(raw_answers, idxmap):
    norm = np.array([normalize_answer(a) for a in list(raw_answers)])
    valid = norm != ""
    return valid, np.asarray(idxmap, dtype=np.int64)[valid]


def se_strict(raw_answers, idxmap, logits, entail_idx, min_valid) -> float:
    """Discrete semantic entropy (our implementation): argmax bidirectional entailment + transitive closure."""
    valid, idx_valid = _valid_slice(raw_answers, idxmap)
    if int(valid.sum()) < min_valid:
        return float("nan")
    adj = argmax_entail_adjacency(logits, entail_idx)
    _, comp = connected_components(csr_matrix(adj), directed=False)
    return _entropy_from_labels(comp[idx_valid])


def se_tau05(raw_answers, idxmap, logits, entail_idx, min_valid) -> float:
    """Sensitivity variant: single-linkage clustering at distance cut 0.5."""
    valid, idx_valid = _valid_slice(raw_answers, idxmap)
    if int(valid.sum()) < min_valid:
        return float("nan")
    P_uniq = convert_logits_to_pent(logits, entail_idx)
    D = nli_to_distance(expand_to_mm(P_uniq, idx_valid), mode="min")
    return _entropy_from_labels(hac_labels(D, linkage="single", cut=0.5))


# ---------------------------- VQA correctness + gate ----------------------------

_PUNCT = re.compile(r"[^\w\s]")
_ARTICLES = re.compile(r"\b(a|an|the)\b")
# Official VQA-eval number-word map (manualMap in vqaEval.py): applied per word.
_NUMBER_WORDS = {"none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
                 "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}


def _vqa_norm(s) -> str:
    t = str(s).lower().strip()
    t = t.replace("'", "")          # drop apostrophes WITHOUT a space: can't -> cant, don't -> dont
    t = _PUNCT.sub(" ", t)
    t = " ".join(_NUMBER_WORDS.get(w, w) for w in t.split())
    t = _ARTICLES.sub(" ", t)
    return " ".join(t.split())


def _refs_list(refs):
    if isinstance(refs, str):
        return [r for r in re.split(r"[;,]", refs) if r.strip()]
    return list(np.asarray(refs).ravel())


def vqa_accuracy(a0, refs) -> float:
    pred = _vqa_norm(a0)
    matches = sum(1 for r in _refs_list(refs) if _vqa_norm(r) == pred and pred != "")
    return min(matches / 3.0, 1.0)


def label_spotcheck(df, n=20, seed=20261018) -> list:
    """Stratified ~n rows (item_id, question, a0, refs, acc) for hand-checking labels (spec §7).

    Samples about half correct and half wrong so a human sees both directions.
    """
    accs = np.array([vqa_accuracy(a, r) for a, r in zip(df["a0"], df["refs"])], dtype=float)
    err = np.flatnonzero(accs < 0.5)
    corr = np.flatnonzero(accs >= 0.5)
    rng = np.random.default_rng(seed)
    n_err = min(len(err), n // 2)
    n_corr = min(len(corr), n - n_err)
    pick = np.concatenate([rng.choice(err, n_err, replace=False) if n_err else np.array([], dtype=int),
                           rng.choice(corr, n_corr, replace=False) if n_corr else np.array([], dtype=int)])
    rows = []
    for i in sorted(pick.tolist()):
        r = df.iloc[i]
        rows.append({"item_id": py_scalar(r["item_id"]),
                     "question": r["question"], "a0": r["a0"],
                     "refs": [str(x) for x in np.asarray(r["refs"]).ravel()],
                     "acc": float(accs[i])})
    return rows


def auroc_gate(scores_a, scores_b, errors, seed=20261018, n_boot=10000) -> dict:
    a = np.asarray(scores_a, float)
    b = np.asarray(scores_b, float)
    y = np.asarray(errors, int)
    auc_a = float(roc_auc_score(y, a))
    auc_b = float(roc_auc_score(y, b))
    rng = np.random.default_rng(seed)
    n = len(y)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        deltas[i] = (np.nan if y[idx].min() == y[idx].max()
                     else roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx]))
    deltas = deltas[np.isfinite(deltas)]
    if deltas.size == 0:
        lo = hi = float("nan")
    else:
        lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {"auroc_a": auc_a, "auroc_b": auc_b, "delta": auc_a - auc_b,
            "ci_lo": float(lo), "ci_hi": float(hi), "passes": bool(auc_a > auc_b), "n_used": int(n)}


def to_row(signal: dict, cfg_hash: str) -> dict:
    return {"u": float(signal.get("u", float("nan"))),
            "n_clusters": int(signal.get("n_clusters", 0)),
            "n_samples": int(signal.get("n_samples", 0)),
            "n_dropped": int(signal.get("n_dropped", 0)),
            "cluster_entropy": float(signal.get("cluster_entropy", float("nan"))),
            "cfg_hash": cfg_hash}


# ---------------------------- anchor + probe constants (transcribed from VSE Fig. 7) ----------------------------
# Source: arXiv:2606.31407, Fig. 7 (p. 13). Cluster COLORS in the figure equal clusters:
#   Wii  -> 3 colors = sizes [2, 4, 4] (VSE 0.638)
#   dirt -> green covers 8x"dirt" AND "Natural mud turns them brown..."; only "Mud bath/..." is orange = [9, 1] (VSE 0.069)
WII_ANCHOR_QUESTION = "What sport game is the man playing?"
WII_ANCHOR_ANSWERS = [
    "wii tennis", "wii tennis", "wii baseball", "Wii baseball", "wii baseball",
    "wii sport baseball", "Wii sport boxing.", "boxing", "wii boxing", "Wii boxing.",
]
ELEPHANTS_ANCHOR_QUESTION = "What has caused the elephants to turn brown?"
ELEPHANTS_ANCHOR_ANSWERS = [
    "Dirt", "Dirt", "dirt", "dirt", "dirt", "dirt", "dirt",
    "Natural mud turns them brown without paint or chemicals", "dirt", "Mud bath/protective covering.",
]
PROBE_TRIPLES = [
    ("a man playing tennis", "a man hitting a ball with a racket", "a man eating", "a man not playing any sport"),
    ("a red car", "an automobile that is red", "a blue bicycle", "a car that is not red"),
    ("a dog running", "a canine sprinting", "a sleeping cat", "a dog sitting still"),
    ("a bowl of fruit", "fruit in a container", "a glass of water", "an empty bowl"),
    ("a tall building", "a skyscraper", "a small tree", "a hole in the ground"),
    ("a woman reading", "a female perusing a book", "a man swimming", "a woman watching television"),
]
