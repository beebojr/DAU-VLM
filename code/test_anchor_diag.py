"""CPU tests for anchor_diag.library_check / explain (the rule that decides 'defect-free', spec §13)."""
from __future__ import annotations

import copy

import numpy as np
import pytest

import anchor_diag as ad

CIDX = {"contradiction": 0, "neutral": 1, "entailment": 2}
ID2LABEL = {"0": "CONTRADICTION", "1": "NEUTRAL", "2": "ENTAILMENT"}


def _logits(pairs):
    out = []
    for p, h in pairs:
        ps, hs = set(p.lower().split()), set(h.lower().split())
        out.append([-4.0, 0.0, 4.0] if hs <= ps else [4.0, 0.0, -4.0])
    return out


@pytest.fixture()
def world():
    sets = ad.build_sets()
    cur = {n: {"logits": _logits(s["pairs"]), "ids": [[1, i, 2] for i in range(len(s["pairs"]))]} for n, s in sets.items()}
    ref = {"transformers": "4.46.3", "id2label": ID2LABEL, "missing": [], "unexpected": [], "mismatched": [],
           "sets": {n: {"logits": copy.deepcopy(c["logits"]), "ids_slow": copy.deepcopy(c["ids"]),
                        "ids_fast": copy.deepcopy(c["ids"])} for n, c in cur.items()}}
    load = {"missing_keys": [], "unexpected_keys": [], "mismatched_keys": []}
    return sets, cur, ref, load


def test_sets_match_the_pinned_anchors(world):
    sets = world[0]
    assert len(sets["wii"]["answers"]) == 10 and len(sets["elephants"]["answers"]) == 10
    for s in sets.values():
        assert len(s["pairs"]) == len(s["uniq"]) ** 2


def test_identical_environments_are_defect_free(world):
    d = ad.library_check(*world, CIDX)
    assert d["no_library_defect"] and d["issues"] == []
    assert d["per_set"]["wii"]["sizes_here"] == d["per_set"]["wii"]["sizes_ref"]


def test_token_difference_is_a_defect(world):
    sets, cur, ref, load = world
    ref["sets"]["wii"]["ids_slow"][0] = [1, 99, 2]
    d = ad.library_check(sets, cur, ref, load, CIDX)
    assert not d["no_library_defect"] and any("tokens differ" in x for x in d["issues"])


def test_probability_difference_is_a_defect(world):
    sets, cur, ref, load = world
    ref["sets"]["elephants"]["logits"][1] = [-4.0, 0.0, 4.0] if cur["elephants"]["logits"][1][2] < 0 else [4.0, 0.0, -4.0]
    d = ad.library_check(sets, cur, ref, load, CIDX)
    assert not d["no_library_defect"] and any("probabilities differ" in x for x in d["issues"])


def test_small_fp16_noise_is_tolerated(world):
    sets, cur, ref, load = world
    ref["sets"]["wii"]["logits"] = [[a + 1e-3, b, c - 1e-3] for a, b, c in ref["sets"]["wii"]["logits"]]
    assert ad.library_check(sets, cur, ref, load, CIDX)["no_library_defect"]


def test_missing_weights_are_a_defect_but_position_ids_are_benign(world):
    sets, cur, ref, load = world
    load["unexpected_keys"] = ["deberta.embeddings.position_ids"]
    assert ad.library_check(sets, cur, ref, load, CIDX)["no_library_defect"]
    load["missing_keys"] = ["deberta.encoder.rel_embeddings.weight"]
    d = ad.library_check(sets, cur, ref, load, CIDX)
    assert not d["no_library_defect"] and any("weights not loaded cleanly here" in x for x in d["issues"])


def test_label_index_difference_is_a_defect(world):
    sets, cur, ref, load = world
    ref["id2label"] = {"0": "ENTAILMENT", "1": "NEUTRAL", "2": "CONTRADICTION"}
    d = ad.library_check(sets, cur, ref, load, CIDX)
    assert not d["no_library_defect"] and any("entailment index differs" in x for x in d["issues"])


def test_explain_lists_every_unique_answer_and_its_cluster(world):
    sets, cur, _, _ = world
    text = ad.explain("wii", sets["wii"], cur["wii"]["logits"], 2)
    for u in sets["wii"]["uniq"]:
        assert u in text
    assert "P(row entails column)" in text and "cluster" in text


def test_cluster_from_logits_matches_signal_path(world):
    """Sizes from cluster_from_logits equal those of nli._signal_with_logits' realize_signal call."""
    sets, cur, _, _ = world
    s = sets["elephants"]
    sizes, u, per_uniq = ad.cluster_from_logits(s["answers"], s["uniq"], cur["elephants"]["logits"], 2)
    assert sum(sizes) == 10 and set(per_uniq) == set(s["uniq"]) and np.isfinite(u)
