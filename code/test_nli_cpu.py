"""CPU mapping/batching tests for nli.py using a stub torch + fake tokenizer/model.

Needs neither CUDA nor transformers. It exercises the REAL score_pairs / score_entailment_pairs /
score_item code, which the CUDA-gated tests in test_nli.py skip locally.
"""
import contextlib
import sys
import types

import numpy as np
import pytest

import nli
from signals import NLIConfig

CIDX = {"contradiction": 0, "neutral": 1, "entailment": 2}


class _T:                                   # minimal tensor stand-in
    def __init__(self, a): self.a = np.asarray(a)
    def float(self): return self
    def cpu(self): return self
    def numpy(self): return self.a
    def __getitem__(self, k): return _T(self.a[k])


def _f(p, h):                               # deterministic per-(premise, hypothesis) logits
    return [len(p) % 5 + 0.1, len(h) % 7 + 0.2, (sum(map(ord, p)) * 3 + sum(map(ord, h))) % 11 + 0.3]


class _Enc(dict):
    def to(self, device): return self


class _Tok:
    def __call__(self, P, H, return_tensors=None, truncation=None, padding=None, max_length=None):
        assert padding is True, "padding=True is required for ragged batches"
        return _Enc(pairs=list(zip(P, H)))


class _Out: pass


class _Model:
    def __call__(self, pairs):
        o = _Out(); o.logits = _T([_f(p, h) for p, h in pairs]); return o


@pytest.fixture
def stub_torch(monkeypatch):
    tm = types.ModuleType("torch"); tm.no_grad = lambda: contextlib.nullcontext()
    nnm = types.ModuleType("torch.nn"); fn = types.ModuleType("torch.nn.functional")

    def softmax(x, dim=-1):
        a = x.a; e = np.exp(a - a.max(axis=dim, keepdims=True)); return _T(e / e.sum(axis=dim, keepdims=True))
    fn.softmax = softmax; nnm.functional = fn; tm.nn = nnm
    for name, mod in (("torch", tm), ("torch.nn", nnm), ("torch.nn.functional", fn)):
        monkeypatch.setitem(sys.modules, name, mod)


CFG = NLIConfig(batch_size=3)               # small batches force cells to straddle batch boundaries


def test_score_pairs_cell_mapping_across_batches(stub_torch):
    uniq, pairs = nli.build_pair_inputs(["Cricket.", "tennis", "wii boxing", "cricket", "Mud bath"], "What sport?", "with_q")
    U = len(uniq)
    L = nli.score_pairs(pairs, U, _Model(), _Tok(), CFG, "cpu")
    assert L.shape == (U, U, 3) and L.dtype == np.float32
    for i in range(U):
        for j in range(U):
            assert np.allclose(L[i, j], _f(f"What sport? {uniq[i]}", f"What sport? {uniq[j]}"))


@pytest.mark.parametrize("answers,U", [([], 0), (["only"], 1)])
def test_score_pairs_degenerate_sizes(stub_torch, answers, U):
    uniq, pairs = nli.build_pair_inputs(answers, "Q?", "no_q")
    assert nli.score_pairs(pairs, len(uniq), _Model(), _Tok(), CFG, "cpu").shape == (U, U, 3)


def test_score_entailment_pairs_is_softmax_on_entailment_column(stub_torch):
    pairs = [(f"p{i}", f"h{i % 3}") for i in range(7)]
    got = nli.score_entailment_pairs([p for p, _ in pairs], [h for _, h in pairs], _Model(), _Tok(), CFG, "cpu", CIDX)
    ref = [np.exp(_f(p, h))[2] / np.exp(_f(p, h)).sum() for p, h in pairs]
    assert np.allclose(got, ref)
    assert nli.score_entailment_pairs([], [], _Model(), _Tok(), CFG, "cpu", CIDX).shape == (0,)


def test_score_item_row_is_consistent(stub_torch):
    answers = ["Cricket.", "tennis", "wii boxing", "cricket", "Mud bath"] * 2
    row = nli.score_item({"item_id": 7, "question": "What sport?", "answers_txt": answers, "answers_vis": ["cricket"] * 10},
                         _Model(), _Tok(), CFG, "cpu", CIDX)
    assert row["idxmap_txt_with_q"] == [0, 2, 3, 0, 1] * 2          # uniq sorted: cricket, mud bath, tennis, wii boxing
    assert len(row["logits_txt_with_q"]) == row["n_uniq_txt_with_q"] ** 2 * 3
    assert row["id2label_json"] == '{"0": "contradiction", "1": "neutral", "2": "entailment"}'


# ---------------------------- pre-cache report + NaN guard (CPU, stub) ----------------------------

def test_run_precache_checks_reports_schema_and_artifacts(stub_torch):
    rep = nli.run_precache_checks(_Model(), _Tok(), CIDX, CFG, "cpu")
    assert {"wii_ok", "elephants_ok", "probe_ok", "fp16_ok", "checks", "artifacts"} <= set(rep)
    assert {"sizes", "vse", "ok"} <= set(rep["checks"]["wii"])
    assert {"sizes", "vse", "ok"} <= set(rep["checks"]["elephants"])
    assert {"para", "unrel", "contra", "ok"} <= set(rep["checks"]["probe"])
    assert {"wii_uniq", "wii_logits", "elephants_uniq", "elephants_logits",
            "probe_premises", "probe_hypotheses", "probe_buckets", "probe_p_ent"} <= set(rep["artifacts"])
    assert rep["artifacts"]["probe_p_ent"].shape == (len(nli.PROBE_TRIPLES) * 3,)
    assert rep["artifacts"]["wii_logits"].shape == (len(rep["artifacts"]["wii_uniq"]),) * 2 + (3,)
    assert rep["artifacts"]["elephants_logits"].shape == (len(rep["artifacts"]["elephants_uniq"]),) * 2 + (3,)
    assert rep["artifacts"]["wii_uniq"].dtype.kind == "U"      # no pickled object arrays


def test_artifacts_savez_roundtrip_without_pickle(stub_torch, tmp_path):
    rep = nli.run_precache_checks(_Model(), _Tok(), CIDX, CFG, "cpu")
    path = tmp_path / "precache_anchors.npz"
    np.savez(path, **rep["artifacts"])
    with np.load(path) as z:                                   # allow_pickle=False by default
        assert z["wii_uniq"].tolist() == list(rep["artifacts"]["wii_uniq"])
        assert z["probe_buckets"].tolist() == list(rep["artifacts"]["probe_buckets"])


class _ModelNaN(_Model):
    def __call__(self, pairs):
        o = _Out()
        arr = [_f(p, h) for p, h in pairs]
        if arr:
            arr[0] = [float("nan"), 0.0, 0.0]
        o.logits = _T(arr)
        return o


def test_non_finite_logits_raise(stub_torch):
    uniq, pairs = nli.build_pair_inputs(["a", "b"], "Q?", "with_q")
    with pytest.raises(ValueError, match="non-finite"):
        nli.score_pairs(pairs, len(uniq), _ModelNaN(), _Tok(), CFG, "cpu")
    with pytest.raises(ValueError, match="non-finite"):
        nli.score_entailment_pairs(["a"], ["b"], _ModelNaN(), _Tok(), CFG, "cpu", CIDX)
