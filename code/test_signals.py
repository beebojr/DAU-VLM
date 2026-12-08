"""CPU tests for the signals layer (no torch/transformers)."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from signals import (ANCHORS_TRANSCRIBED, ClusterConfig, NLIConfig, PRIMARY_CLUSTER_CONFIG,
                     argmax_entail_adjacency, auroc_gate, canonical_hash, convert_logits_to_pent,
                     expand_to_mm, label_spotcheck, normalize_answer, realize_signal, se_strict,
                     se_tau05, to_row, vqa_accuracy)
from k01_sanity import k01_sanity, signals_sanity

CFG = dataclasses.replace(PRIMARY_CLUSTER_CONFIG, min_valid=2)


# ---------------------------- Task 1: normalize / hashes / configs ----------------------------

def test_normalize_answer_strips_lowercases_and_drops_one_trailing_period():
    assert normalize_answer("  Cricket. ") == "cricket"
    assert normalize_answer("BASEBALL") == "baseball"
    assert normalize_answer("a ball..") == "a ball."
    assert normalize_answer("   ") == ""
    assert normalize_answer(None) == ""


def test_nli_hash_is_stable_and_sensitive():
    a = NLIConfig(model_id="m", revision="r1", dtype="float16", template_id="v1", max_length=128, batch_size=128)
    b = NLIConfig(model_id="m", revision="r1", dtype="float16", template_id="v1", max_length=128, batch_size=128)
    c = NLIConfig(model_id="m", revision="r2", dtype="float16", template_id="v1", max_length=128, batch_size=128)
    assert a.nli_hash() == b.nli_hash() and a.nli_hash() != c.nli_hash() and len(a.nli_hash()) == 16


def test_nli_hash_changes_when_template_text_changes(monkeypatch):
    from signals import NLI_TEMPLATES
    cfg = NLIConfig()
    before = cfg.nli_hash()
    monkeypatch.setitem(NLI_TEMPLATES, "with_q", "{question} || {answer}")
    assert cfg.nli_hash() != before


def test_cluster_row_hash_depends_on_nli_hash_and_cluster_fields():
    nli = NLIConfig()
    cfg = ClusterConfig()
    assert cfg.row_hash(nli.nli_hash()) != ClusterConfig(cut=0.6).row_hash(nli.nli_hash())
    other = NLIConfig(revision="r2")
    assert cfg.row_hash(nli.nli_hash()) != cfg.row_hash(other.nli_hash())


def test_nli_templates_are_the_preregistered_verbatim_strings():
    from signals import NLI_TEMPLATES
    assert NLI_TEMPLATES == {"with_q": "{question} {answer}", "no_q": "{answer}"}


def test_primary_cluster_config_is_the_preregistered_values():
    c = PRIMARY_CLUSTER_CONFIG
    assert (c.question_variant, c.nli_mode, c.linkage, c.cut, c.pair_mode,
            c.normalize, c.tie_break, c.min_valid) == \
           ("with_q", "mean", "average", 0.5, "ordered", False, "mean", 8)


def test_canonical_hash_ignores_key_order():
    assert canonical_hash({"a": 1, "b": 2}) == canonical_hash({"b": 2, "a": 1})


def test_canonical_hash_accepts_numpy_scalars_and_arrays():
    assert canonical_hash({"item_id": np.int64(7)}) == canonical_hash({"item_id": 7})
    assert canonical_hash({"x": np.float32(0.5)}) == canonical_hash({"x": 0.5})
    assert canonical_hash({"v": np.array([1, 2])}) == canonical_hash({"v": [1, 2]})


def test_anchors_are_transcribed_and_sized():
    from signals import (ELEPHANTS_ANCHOR_ANSWERS, WII_ANCHOR_ANSWERS, ELEPHANTS_ANCHOR_QUESTION,
                         WII_ANCHOR_QUESTION, PROBE_TRIPLES)
    assert ANCHORS_TRANSCRIBED is True
    assert len(WII_ANCHOR_ANSWERS) == 10 and len(ELEPHANTS_ANCHOR_ANSWERS) == 10
    assert not any(a.startswith("REPLACE_ME") for a in WII_ANCHOR_ANSWERS + ELEPHANTS_ANCHOR_ANSWERS)
    assert WII_ANCHOR_QUESTION and ELEPHANTS_ANCHOR_QUESTION
    assert len(PROBE_TRIPLES) == 6 and all(len(t) == 4 for t in PROBE_TRIPLES)


# ---------------------------- Task 2: logits -> P / adjacency / expansion ----------------------------

def test_convert_logits_softmax_and_diagonal():
    L = np.array([[[0, 0, 10], [0, 0, 1]], [[0, 0, 0], [0, 0, 9]]], dtype=np.float32)
    P = convert_logits_to_pent(L, entail_idx=2)
    assert P.shape == (2, 2) and P[0, 0] == 1.0 and P[1, 1] == 1.0 and np.isfinite(P).all()


def test_convert_logits_is_not_symmetrised():
    L = np.zeros((2, 2, 3), dtype=np.float32)
    L[0, 1, 2] = 5.0
    P = convert_logits_to_pent(L, entail_idx=2)
    assert P[0, 1] > P[1, 0]


def test_argmax_adjacency_requires_both_directions():
    L = np.zeros((3, 3, 3), dtype=np.float32)
    L[0, 1, 2] = 5.0; L[1, 0, 2] = 5.0; L[0, 2, 2] = 5.0
    adj = argmax_entail_adjacency(L, entail_idx=2)
    assert adj[0, 1] and adj[1, 0] and adj[0, 2] == False
    assert adj[0, 0] and adj[1, 1] and adj[2, 2]


def test_expand_to_mm_maps_identical_samples_to_distance_zero():
    P_uniq = np.array([[1.0, 0.3], [0.3, 1.0]])
    P = expand_to_mm(P_uniq, np.array([0, 1, 0, 1]))
    assert P.shape == (4, 4) and P[0, 2] == 1.0 and P[1, 3] == 1.0


# ---------------------------- Task 3: realize_signal ----------------------------

def test_realize_signal_is_order_independent():
    L = np.zeros((4, 4, 3), dtype=np.float32)
    L[0, 1, 2] = 5.0; L[1, 0, 2] = 5.0
    raw = ["alpha", "beta", "Gamma.", "beta"]
    idx = np.array([0, 1, 2, 1])
    perm = np.array([3, 0, 2, 1])
    a = realize_signal(raw, idx, L, "with_q", CFG, 2)
    b = realize_signal([raw[i] for i in perm], idx[perm], L, "with_q", CFG, 2)
    assert a["u"] == pytest.approx(b["u"]) and a["n_clusters"] == b["n_clusters"]


def test_realize_signal_drops_empty_and_overrides_dropped():
    out = realize_signal(["alpha", "  ", "beta", "gamma"], np.array([0, -1, 1, 2]),
                         np.zeros((3, 3, 3), dtype=np.float32), "with_q", CFG, 2)
    assert out["n_valid"] == 3 and out["n_dropped"] == 1 and out["n_samples"] == 3


def test_realize_signal_nan_below_min_valid():
    cfg = dataclasses.replace(PRIMARY_CLUSTER_CONFIG, min_valid=4)
    out = realize_signal(["a", "b"], np.array([0, 1]), np.zeros((2, 2, 3), np.float32), "with_q", cfg, 2)
    assert np.isnan(out["u"])


# ---------------------------- Task 4: SE baseline ----------------------------

def test_se_strict_two_groups_equal_mass():
    L = np.zeros((4, 4, 3), dtype=np.float32)
    L[0, 1, 2] = L[1, 0, 2] = L[2, 3, 2] = L[3, 2, 2] = 5.0
    assert se_strict(["a", "b", "c", "d"], np.array([0, 1, 2, 3]), L, 2, min_valid=2) == pytest.approx(np.log(2))


def test_se_strict_single_group_is_zero():
    L = np.zeros((2, 2, 3), dtype=np.float32); L[0, 1, 2] = L[1, 0, 2] = 5.0
    assert se_strict(["a", "b"], np.array([0, 1]), L, 2, min_valid=2) == pytest.approx(0.0)


def test_se_nan_below_min_valid():
    assert np.isnan(se_strict(["a", "b"], np.array([0, 1]), np.zeros((2, 2, 3), np.float32), 2, min_valid=4))


def test_se_tau05_is_finite():
    L = np.zeros((3, 3, 3), dtype=np.float32); L[0, 1, 2] = L[1, 0, 2] = 5.0
    v = se_tau05(["a", "b", "c"], np.array([0, 1, 2]), L, 2, min_valid=2)
    assert np.isfinite(v) and v >= 0.0


def test_se_strict_transitive_closure_merges_chain():
    # 0<->1 and 1<->2 entailed, 0<->2 NOT entailed -> one component (transitive closure).
    L = np.zeros((3, 3, 3), dtype=np.float32)
    L[0, 1, 2] = L[1, 0, 2] = 5.0
    L[1, 2, 2] = L[2, 1, 2] = 5.0
    assert se_strict(["a", "b", "c"], np.array([0, 1, 2]), L, 2, min_valid=2) == pytest.approx(0.0)


def test_se_strict_and_tau05_can_disagree():
    # Spec 11: the two SE rules are genuinely different; check they diverge on some inputs.
    rng = np.random.default_rng(0)
    idx = np.arange(6)
    diffs = 0
    for _ in range(50):
        L = rng.normal(size=(6, 6, 3)).astype(np.float32)
        a = se_strict([f"a{i}" for i in idx], idx, L, 2, min_valid=2)
        b = se_tau05([f"a{i}" for i in idx], idx, L, 2, min_valid=2)
        if not np.isclose(a, b):
            diffs += 1
    assert diffs > 0


# ---------------------------- Task 5: VQA correctness / gate / to_row ----------------------------

def test_vqa_accuracy_official_normalization():
    assert vqa_accuracy("cricket", ["Cricket.", "a bat sport", "cricket"]) == pytest.approx(2 / 3)
    assert vqa_accuracy("cricket", ["cricket", "cricket", "cricket"]) == 1.0
    assert vqa_accuracy("cricket", ["tennis", "tennis", "tennis"]) == 0.0
    assert vqa_accuracy("the sun", ["sun", "sunny", "moon"]) == pytest.approx(1 / 3)


def test_vqa_accuracy_accepts_ndarray_and_csv_string():
    assert vqa_accuracy("cricket", np.array(["cricket", "cricket", "cricket"])) == 1.0
    assert vqa_accuracy("cricket", "cricket;cricket;cricket") == 1.0


def test_vqa_accuracy_contractions_and_no_substring_corruption():
    assert vqa_accuracy("don't", ["dont", "dont", "dont"]) == 1.0
    assert vqa_accuracy("can't", ["cant", "cant", "cant"]) == 1.0
    assert vqa_accuracy("won't", ["wont", "wont", "wont"]) == 1.0
    assert vqa_accuracy("isn't", ["isnt", "isnt", "isnt"]) == 1.0
    assert vqa_accuracy("cantaloupe", ["cantaloupe", "cantaloupe", "cantaloupe"]) == 1.0
    assert vqa_accuracy("can't", ["cantaloupe", "cantaloupe", "cantaloupe"]) == 0.0  # no false cross-match


def test_vqa_accuracy_maps_number_words_like_official_vqa():
    assert vqa_accuracy("2", ["two", "two", "two"]) == 1.0
    assert vqa_accuracy("two", ["2", "2", "2"]) == 1.0
    assert vqa_accuracy("none", ["0", "0", "0"]) == 1.0
    assert vqa_accuracy("zero", ["none", "none", "none"]) == 1.0
    assert vqa_accuracy("eleven", ["11", "11", "11"]) == 0.0  # the official map covers none/zero..ten only


def test_label_spotcheck_mixes_both_classes_and_recomputes_accuracy():
    df = pd.DataFrame({
        "item_id": list(range(6)),
        "question": ["q"] * 6,
        "a0": ["cat", "cat", "cat", "dog", "dog", "dog"],
        "refs": [["cat"] * 3, ["dog"] * 3, ["cat", "dog", "bird"], ["dog"] * 3, ["cat"] * 3, ["bird"] * 3],
    })
    rows = label_spotcheck(df, n=4, seed=1)
    assert len(rows) == 4
    accs = [r["acc"] for r in rows]
    assert any(v >= 0.5 for v in accs) and any(v < 0.5 for v in accs)   # both classes represented
    for r in rows:
        row = df.loc[df["item_id"] == r["item_id"]].iloc[0]
        assert r["acc"] == vqa_accuracy(row["a0"], row["refs"])
        assert isinstance(r["item_id"], int) and all(isinstance(x, str) for x in r["refs"])
    one = pd.DataFrame({"item_id": [0, 1], "question": ["q"] * 2, "a0": ["cat"] * 2,
                        "refs": [["cat"] * 3, ["cat"] * 3]})
    assert len(label_spotcheck(one, n=4, seed=1)) == 2                  # single-class df still works


def test_auroc_gate_detects_a_clear_separation():
    rng = np.random.default_rng(0)
    errors = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    good = np.where(errors == 1, 0.9, 0.1) + rng.normal(0, 0.01, 8)
    bad = np.full(8, 0.5)
    out = auroc_gate(good, bad, errors, n_boot=200)
    assert out["auroc_a"] > out["auroc_b"] and out["passes"] is True


def test_auroc_gate_handles_ties_with_average_rank():
    out = auroc_gate(np.full(4, 0.5), np.full(4, 0.5), np.array([0, 1, 0, 1]), n_boot=50)
    assert out["auroc_a"] == pytest.approx(0.5)


def test_to_row_has_stable_schema_and_hash():
    row = to_row({"u": 0.3, "n_clusters": 2, "n_samples": 10, "n_dropped": 0, "cluster_entropy": 0.5}, "abc123")
    assert set(row) == {"u", "n_clusters", "n_samples", "n_dropped", "cluster_entropy", "cfg_hash"}
    assert row["cfg_hash"] == "abc123"


# ---------------------------- Task 6: sanity metrics ----------------------------

def test_k01_sanity_counts_unique_strings_with_scalar_seed_columns():
    df = pd.DataFrame({
        "answers_txt": [["a", "a"] + ["b"] * 8, ["x", "x"] + ["z"] * 8],
        "answers_vis": [["c", "c"] + ["d"] * 8, ["y", "y"] + ["w"] * 8],
        "seed_model": [0, 0],
        "seed_perturb": [5, 6],
    })
    out = k01_sanity(df)
    assert out["unique_string_median"] == 2.0
    assert out["empty_rate_txt"] == 0.0 and out["empty_rate_vis"] == 0.0
    assert out["n_unique_seed_model"] == 1 and out["n_unique_seed_perturb"] == 2
    assert out["seeds_ok"] is True


def test_k01_sanity_reports_separate_empty_rates():
    df = pd.DataFrame({
        "answers_txt": [["", "", "a", "a"]],     # 2/4 empty
        "answers_vis": [["b", "b", "b", "b"]],   # 0/4 empty
        "seed_model": [0],
        "seed_perturb": [1],
    })
    out = k01_sanity(df)
    assert out["empty_rate_txt"] == pytest.approx(0.5)
    assert out["empty_rate_vis"] == 0.0


def test_k01_sanity_single_string_fraction_detects_collapse():
    df = pd.DataFrame({
        "answers_txt": [["a"] * 10, ["a", "b"] * 5],
        "answers_vis": [["a"] * 10, ["a"] * 10],
        "seed_model": [0, 0],
        "seed_perturb": [5, 6],
    })
    out = k01_sanity(df)
    assert out["frac_txt_single_string"] == 0.5   # one item collapsed -> T=0-like sampling
    assert out["frac_vis_single_string"] == 1.0   # perturbation produced no variation


def test_signals_sanity_frac_and_undefined():
    df = pd.DataFrame({"u_txt": [0.1, 0.5, np.nan], "u_vis": [0.3, 0.2, np.nan]})
    out = signals_sanity(df)
    assert out["frac_uvis_gt_utxt_proxy"] == pytest.approx(0.5)
    assert out["undefined_frac_txt"] == pytest.approx(1 / 3)
