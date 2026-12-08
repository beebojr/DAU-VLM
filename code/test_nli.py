"""Tests for code/nli.py. Torch-free pair-building tests run everywhere; model tests need CUDA."""
import numpy as np
import pytest

from signals import NLIConfig, canonical_hash

CFG = NLIConfig()


def _has_model():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


requires_gpu = pytest.mark.skipif(not _has_model(), reason="needs CUDA + transformers")


# ---------------------------- torch-free: pair grid ----------------------------

def test_build_pair_inputs_full_grid():
    from nli import build_pair_inputs
    uniq, pairs = build_pair_inputs(["Cricket.", " cricket ", "tennis"], "What sport?", "with_q")
    assert uniq == ["cricket", "tennis"]
    assert len(pairs) == 4                       # full UxU grid incl. diagonal
    assert pairs[0] == ("What sport? cricket", "What sport? cricket")


def test_build_pair_inputs_no_question_variant():
    from nli import build_pair_inputs
    uniq, pairs = build_pair_inputs(["cat", "dog"], "What?", "no_q")
    assert uniq == ["cat", "dog"]
    assert pairs == [("cat", "cat"), ("cat", "dog"), ("dog", "cat"), ("dog", "dog")]


def test_build_pair_inputs_counts_toward_U_squared():
    from nli import build_pair_inputs
    _, pairs = build_pair_inputs(["a", "b", "c", "a"], "Q?", "with_q")
    assert len(pairs) == 9                       # 3 unique -> 3x3


def test_checkpoint_mismatches_flags_stale_rows():
    from nli import checkpoint_mismatches
    item = {"item_id": 7, "question": "What sport?", "answers_txt": ["cricket", "tennis"],
            "answers_vis": ["cricket", "tennis"]}

    def row(**kw):
        base = {"item_id": 7, "nli_hash": CFG.nli_hash(),
                "input_sha256": canonical_hash({"item_id": 7, "question": item["question"],
                                                "answers_txt": item["answers_txt"],
                                                "answers_vis": item["answers_vis"]})}
        base.update(kw)
        return base

    assert checkpoint_mismatches([row()], [item], CFG) == []
    assert checkpoint_mismatches([row(nli_hash="other")], [item], CFG) == [7]
    assert checkpoint_mismatches([row(input_sha256="other")], [item], CFG) == [7]
    assert checkpoint_mismatches([row(item_id=8)], [item], CFG) == [8]
    assert checkpoint_mismatches([{"item_id": 7}], [item], CFG) == [7]
    assert checkpoint_mismatches([], [item], CFG) == []


# ---------------------------- model-gated ----------------------------

@requires_gpu
def test_score_item_row_schema():
    from nli import load_nli_model, score_item
    model, tok, cidx = load_nli_model(CFG, "cuda")
    row = score_item({"item_id": "x1", "question": "What sport?",
                      "answers_txt": ["cricket"] * 10, "answers_vis": ["cricket"] * 10},
                     model, tok, CFG, "cuda", cidx)
    for c in ("txt_with_q", "txt_no_q", "vis_with_q", "vis_no_q"):
        assert f"uniq_{c}" in row and f"idxmap_{c}" in row and f"logits_{c}" in row and f"n_uniq_{c}" in row
    for k in ("entail_idx", "neutral_idx", "contra_idx", "id2label_json", "max_length",
              "batch_size", "normalizer_version", "input_sha256", "nli_hash", "model_revision"):
        assert k in row
    assert len(row["logits_txt_with_q"]) == row["n_uniq_txt_with_q"] ** 2 * 3


@requires_gpu
def test_precache_checks_schema():
    from nli import load_nli_model, run_precache_checks
    model, tok, cidx = load_nli_model(CFG, "cuda")
    rep = run_precache_checks(model, tok, cidx, CFG, "cuda")
    assert {"wii_ok", "elephants_ok", "probe_ok", "fp16_ok", "checks", "artifacts"} <= set(rep)
    assert "checks" in rep and "wii" in rep["checks"]
    assert {"wii_uniq", "wii_logits", "elephants_uniq", "elephants_logits",
            "probe_premises", "probe_hypotheses", "probe_buckets", "probe_p_ent"} <= set(rep["artifacts"])


# ---------------------------- torch-free: Task 8 interface ----------------------------

def test_task8_entrypoints_exist():
    from nli import signal_from_answers, run_precache_checks, fp16_vs_fp32_check
    assert callable(signal_from_answers) and callable(run_precache_checks) and callable(fp16_vs_fp32_check)


def test_py_scalar_and_resolved_revision():
    import types

    from nli import _resolved_revision
    from signals import py_scalar
    assert py_scalar(np.int64(3)) == 3 and isinstance(py_scalar(np.int64(3)), int)
    assert py_scalar("x1") == "x1"
    cfg = NLIConfig()
    assert _resolved_revision(types.SimpleNamespace(config=types.SimpleNamespace(_commit_hash="abc123")), cfg) == "abc123"
    assert _resolved_revision(types.SimpleNamespace(config=types.SimpleNamespace()), cfg) == "main"
    assert _resolved_revision(types.SimpleNamespace(), cfg) == "main"
