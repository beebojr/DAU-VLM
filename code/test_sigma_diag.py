"""CPU tests for sigma_diag.py (K05 σ diagnostic)."""
import json

import pytest

import sigma_diag as sd


def rec(item, a0="cat", flips=None, sampled_extra=None, refs=None):
    """Synthetic record: at each σ, `flips[σ]` of the M greedy answers differ from a0."""
    flips = flips or {}
    sampled_extra = sampled_extra or {}
    r = {"item": item, "a0": a0, "refs": refs or ["cat"] * 10, "clean_greedy": [a0] * sd.M,
         "clean_sampled": [a0] * 6 + ["dog", "dog", "kitten", "a cat"], "grey": "nothing", "greedy": {}, "sampled": {}}
    for s in sd.SIGMAS:
        k = flips.get(s, 0)
        r["greedy"][str(s)] = ["dog"] * k + [a0] * (sd.M - k)
        r["sampled"][str(s)] = list(r["clean_sampled"][: sd.M - len(sampled_extra.get(s, []))]) + sampled_extra.get(s, [])
    return r


def test_item_stats_counts_flips_uniques_and_accuracy():
    st = sd.item_stats(rec(500, flips={20: 3, 80: 10}, sampled_extra={80: ["bird", "horse", "zebra"]}))
    assert st["batch_flip"] == 0 and st["flip_10"] == 0 and st["flip_20"] == 0.3 and st["flip_80"] == 1.0
    assert st["uniq_0"] == 3                       # cat (a cat normalizes to cat), dog, kitten
    assert st["uniq_80"] == 5        # cat, dog (first 7 clean samples) + bird, horse, zebra
    assert st["acc_clean"] == 1.0 and st["acc_greedy_80"] == 0.0
    assert st["share_a0_0"] == pytest.approx(0.7) and st["grey_flip"] == 1.0


def test_verdicts_weak_effect_supports_the_r3_hypothesis():
    recs = [sd.item_stats(rec(i, flips={10: 0, 20: 0, 40: 1, 80: 2})) for i in sd.DEV]   # σ=80: flip 0.2, accuracy 0.8 = floor
    s = sd.summarize(recs); v = sd.verdicts(s)
    assert s["sigma"]["20"]["flip"] == 0 and s["sigma"]["20"]["d_uniq_ci95"] == [0, 0]
    assert v["H_r3_sigma20_adds_little_beyond_sampling"] and v["sigma_star_proposal"] == 80 and v["batch_control_ok"]


def test_verdicts_strong_effect_rejects_it_and_respects_the_accuracy_floor():
    recs = [sd.item_stats(rec(i, flips={10: 1, 20: 3, 40: 6, 80: 10}, sampled_extra={20: ["bird", "horse"]}))
            for i in sd.DEV]
    s = sd.summarize(recs); v = sd.verdicts(s)
    assert not v["H_r3_sigma20_adds_little_beyond_sampling"]
    # σ=20: flip 0.3 >= 0.2 and accuracy 0.7 >= 0.8 * 1.0? no -> σ=20 fails the floor; σ=40 accuracy 0.4 fails too
    assert v["sigma_star_proposal"] is None


def test_batch_control_detects_numerical_noise():
    rs = [rec(i) for i in sd.DEV]
    for r in rs:
        r["clean_greedy"][0] = "dog"                # 10% of clean copies differ
    v = sd.verdicts(sd.summarize([sd.item_stats(r) for r in rs]))
    assert not v["batch_control_ok"]


def test_main_refuses_non_dev_items_and_writes_reports(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text("\n".join(json.dumps(rec(i)) for i in sd.DEV))
    s, v = sd.main(["--answers", str(p), "--out-dir", str(tmp_path / "out")])
    assert (tmp_path / "out/k05_report.md").read_text().count("| 80 |") == 1
    p.write_text("\n".join(json.dumps(rec(i)) for i in range(400, 500)))
    with pytest.raises(AssertionError):
        sd.main(["--answers", str(p), "--out-dir", str(tmp_path / "out2")])
