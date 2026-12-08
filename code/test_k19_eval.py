"""Tests for code/k19_eval.py on synthetic K19 outputs.

The CAL / TEST labels, signals and U_v are the real saved K16-K18 data; only the K19 features are synthetic: the
hidden state at (layer 20, position A) carries the wrong-answer label, the image features at layer 8 carry the
human 'damaged' label, so a working pipeline must find them. Run: python -m pytest -q code/test_k19_eval.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k18_eval as K18  # noqa: E402
import k19_eval as E  # noqa: E402
import run_decision as R  # noqa: E402

H = 12
RNG = np.random.default_rng(7)


def _write_part(out, part, rows, wrong, damaged):
    n = len(rows)
    hid = RNG.normal(0, 1, (n, 6, 3, H)).astype(np.float16)
    hid[:, E.LAYERS.index(20), E.POS.index("A"), 0] += (3.0 * wrong).astype(np.float16)
    img = RNG.normal(0, 1, (n, 3, H)).astype(np.float16)
    img[:, E.IMG_LAYERS.index(8), 0] += (3.0 * damaged).astype(np.float16)
    with open(out / f"meta_{part}.jsonl", "w") as fh:
        for k0 in range(0, n, 200):
            name = f"hid_{part}_{k0 // 200:03d}.npz"
            sl = slice(k0, k0 + 200)
            np.savez(out / name, items=np.array([r["item"] for r in rows[sl]]), hid=hid[sl], img=img[sl])
            for r in rows[sl]:
                fh.write(json.dumps({**r, "shard": name}) + "\n")


@pytest.fixture(scope="module")
def k19(tmp_path_factory):
    out = tmp_path_factory.mktemp("K19_outputs")
    labels = []
    # Part A: the real 1,634 items in the K16, K17, K18 order, with their real LAVE labels
    rows, wrong, dam = [], [], []
    for r in ("K16", "K17", "K18_scored"):
        d, _ = K18.load(E.INNOV / r)
        items = R.load_d02(E.INNOV / r, E.INNOV / r, "lave")[4]
        for i, ok in zip(items, d["right"]):
            dmg = RNG.random() < 0.4; qid = f"VizWiz_val_{i:08d}"
            rows.append({"set": r[:3], "item": i, "qid": qid, "a0": "x", "mean_logp_stored": -0.5, "n_answer": 2,
                         "prefix_ok": True, "s1_tf": -0.5 - 0.3 * (not ok) + RNG.normal(0, .05), "blank_logp": -1.0,
                         "ve": 0.5 - 0.4 * (not ok), "finite": True, "sec_photo": 0.6, "sec_blank": 0.5})
            wrong.append(not ok); dam.append(dmg)
            labels.append({"image": qid + ".jpg", "flaws": {"BLR": 3 if dmg else 0, "BRT": 0, "DRK": 0, "FRM": 0,
                                                             "NON": 0 if dmg else 5, "OBS": 0, "OTH": 0, "ROT": 0},
                           "unrecognizable": 0})
    _write_part(out, "A", rows, np.array(wrong, float), np.array(dam, float))
    # Part B: 900 synthetic never-used photos
    rows, wrong, dam, judge = [], [], [], []
    for i in range(5000, 5900):
        w = RNG.random() < 0.48; dmg = RNG.random() < 0.4; qid = f"VizWiz_val_{i:08d}"
        rows.append({"set": "NEW", "item": i, "qid": qid, "question": "what?", "a0": "blue" if w else "red", "q": float(RNG.random()),
                     "category": "unanswerable" if (w and RNG.random() < 0.6) else "other", "refs": ["red"] * 10,
                     "sec_gen": 1.9, "sec_q": 0.7, "n_answer": 2, "prefix_ok": True,
                     "s1_tf": -0.5 - 0.3 * w, "blank_logp": -1.0, "ve": 0.5 - 0.4 * w, "finite": True,
                     "sec_photo": 0.6, "sec_blank": 0.5})
        judge.append({"item": i, "score": 0.0 if w else 1.0, "raw": "1" if w else "3", "unexpected": False})
        wrong.append(w); dam.append(dmg)
        labels.append({"image": qid + ".jpg", "flaws": {"BLR": 3 if dmg else 0, "BRT": 0, "DRK": 0, "FRM": 0,
                                                         "NON": 0 if dmg else 5, "OBS": 0, "OTH": 0, "ROT": 0},
                       "unrecognizable": 0})
    rows.append({"set": "NEW", "item": 5900, "qid": "VizWiz_val_00005900", "a0": None, "finite": False, "gen_failed": True})
    wrong.append(False); dam.append(False)
    _write_part(out, "B", rows, np.array(wrong, float), np.array(dam, float))
    json.dump(judge, open(out / "judge_B.json", "w"))
    qdir = tmp_path_factory.mktemp("quality"); json.dump(labels, open(qdir / "val.json", "w"))
    return out, qdir


@pytest.fixture(scope="module")
def rep(k19):
    out, qdir = k19
    return E.evaluate(out, qdir, b=200)


def test_baseline_reproduced(rep):
    assert "stop" not in rep, rep.get("stop")
    assert abs(rep["baseline_check"]["coverage"] - 153 / 544) < 1e-9
    assert rep["n_train"] == 900 and rep["train_excluded"]["failed_or_nonfinite"] == 1


def test_probe_finds_the_planted_layer(rep):
    pc = rep["self_diagnosis"]["probe_choice"]
    assert (pc["layer"], pc["position"]) == (20, "A")
    assert rep["tests"]["K19-H2"]["auroc_S"] > 0.9 and rep["tests"]["K19-H2"]["verdict"] == "supported"


def test_h1_reads_coverage_and_risk(rep):
    h1 = rep["tests"]["K19-H1"]
    assert h1["delta"] > 0 and h1["risk_S"] <= 0.2 + 1e-9 and h1["verdict"] == "supported"
    p = rep["test"]["S"]["per100"]; assert abs(p["right"] + p["wrong"] + p["not_answered"] - 100) < 1e-9


def test_problem_detector(rep):
    pdx = rep["problem_detector"]
    assert pdx["choice"]["layer"] == 8 and pdx["n_photos"] == 1634
    assert pdx["false_alarm_new"]["rate"] < pdx["false_alarm_D2"]["rate"]
    assert rep["tests"]["K19-H3"]["verdict"] in ("supported", "directional")
    assert 0.6 < pdx["blur_hit_new"]["rate"] < 0.9               # threshold set at D2's 75.7% catch rate


def test_secondary_and_holm(rep):
    s = rep["secondary"]
    assert len(s["layer_curve"]) == 18 and s["layer_curve"]["20-A"]["test"] > 0.9
    assert s["three_action"]["answer"] + s["three_action"]["request"] + s["three_action"]["abstain"] == 544
    assert "K19-H1" in s["vqa_label"]["tests"]
    assert set(rep["tests"]["holm"]) == {"K19-H1", "K19-H2", "K19-H3"}
    md = E.report_md(rep); assert "K19-H1" in md and "Which layer knows" in md
    json.dumps(E._jsonable(rep))


def test_stop_when_train_too_small(k19, tmp_path):
    out, _ = k19
    small = tmp_path / "small"; small.mkdir()
    import shutil
    for f in out.glob("*A*"):
        shutil.copy(f, small)
    meta = [json.loads(l) for l in open(out / "meta_B.jsonl")][:300]
    z = np.load(out / "hid_B_000.npz")
    np.savez(small / "hid_B_000.npz", items=z["items"], hid=z["hid"], img=z["img"])
    with open(small / "meta_B.jsonl", "w") as fh:
        for m in meta[:200]:
            fh.write(json.dumps(m) + "\n")
    shutil.copy(out / "judge_B.json", small)
    assert "stop" in E.evaluate(small, None, b=50)
