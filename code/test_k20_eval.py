"""Tests for code/k20_eval.py on synthetic K20 outputs built on the real job list and real stored labels.

The layer-20 feature carries the wrong-answer label and the layer-8 image feature carries 'damaged', so a working
pipeline must rank wrong answers well, flag damaged photos, and give the decisions the right shape.
Run: python -m pytest -q code/test_k20_eval.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "notebooks"))
import build_k20_final_notebook as BK  # noqa: E402
import k20_eval as E  # noqa: E402

H = 12
RNG = np.random.default_rng(11)


@pytest.fixture(scope="module")
def k20(tmp_path_factory):
    out = tmp_path_factory.mktemp("K20_outputs")
    jobs, refs = BK.jobs(E.INP / "K06b_run1", E.INP)
    st = E.stored_labels()
    meta, judge = [], []
    hid = np.zeros((len(jobs), 1, 3, H), np.float16); img = np.zeros((len(jobs), 3, H), np.float16)
    for k, j in enumerate(jobs):
        key = f"{j['split']}|{j['item']}|{j['version']}"
        sp = "fresh" if j["split"] == "fresh" else "val"
        if j["a0"] is None:                                   # Part B new-photo version: synthetic answer + judge
            wrong = RNG.random() < 0.35
            a0 = "x" if wrong else refs[j["item"]][0]
            judge.append({"key": key, "item": j["item"], "version": j["version"], "a0": a0, "score": 0.0 if wrong else 1.0,
                          "raw": "1" if wrong else "3", "unexpected": False})
        else:
            a0 = j["a0"]; wrong = st[(sp, j["item"], j["version"])]["error"] == 1
        hid[k, 0] = RNG.normal(0, 1, (3, H)); hid[k, 0, 2, 0] += 3.0 * wrong
        img[k] = RNG.normal(0, 1, (3, H)); img[k, 1, 0] += 3.0 * (j["version"] in ("blur", "occlude", "lowlight"))
        meta.append({"key": key, "split": j["split"], "item": j["item"], "version": j["version"], "a0": a0, "finite": True,
                     "s1_tf": -0.5 - 0.2 * wrong, "ve": 1.0, "q": 0.6, "sec_photo": 0.7, "sec_blank": 0.7, "sec_q": 0.7})
    with open(out / "meta.jsonl", "w") as fh:
        for s in range(0, len(jobs), 400):
            name = f"hid_{s // 400:03d}.npz"
            np.savez(out / name, keys=np.array([m["key"] for m in meta[s:s + 400]]), hid=hid[s:s + 400], img=img[s:s + 400])
            for m in meta[s:s + 400]:
                fh.write(json.dumps({**m, "shard": name}) + "\n")
    json.dump(judge, open(out / "judge_partB_new.json", "w"))
    json.dump({"sec_gen": 0.9, "sec_photo": 0.7, "sec_blank": 0.7, "sec_q": 0.7}, open(out / "k20_meta.json", "w"))
    return out


@pytest.fixture(scope="module")
def rep(k20):
    return E.run_all(k20, b=200)


def test_runs_and_shapes(rep):
    assert "stop" not in rep, rep.get("stop")
    assert rep["test_questions"] == 273 and rep["n_train"] == 272 + 545 * 7
    assert rep["train_oof_auroc"] > 0.9 and rep["test_auroc_S"] > 0.9
    for c in E.FIRST:
        for p, d in rep["per_condition"][c].items():
            assert abs(d["right_first"] + d["right_new"] + d["wrong"] + d["none"] - 100) < 1e-9
    pl = rep["per_condition"]["blur"]["plain"]
    assert abs(pl["wrong"] - 50.9) < 0.1 and abs(rep["per_condition"]["clean"]["plain"]["wrong"] - 25.3) < 0.1   # real anchors


def test_decision_logic(rep):
    for c in E.FIRST:
        d, a = rep["per_condition"][c]["dau"], rep["per_condition"][c]["aoa"]
        assert d["right_first"] == a["right_first"]            # step 1 is answer-or-abstain
        assert rep["per_condition"][c]["plain"]["requests"] == 0 and a["requests"] == 0
    assert rep["per_condition"]["blur"]["dau"]["requests"] > rep["per_condition"]["clean"]["dau"]["requests"]
    assert rep["photo_check"]["oof_auroc"] > 0.9 and rep["photo_check_used"]


def test_tests_and_report(rep):
    T = rep["tests"]
    assert set(T["holm"]) == {"K20-H1", "K20-H2"} and "verdict" in T["K20-H3"]
    for h in ("K20-H1", "K20-H2"):
        assert T[h]["final"] != "supported" or (T[h]["verdict"] == "supported" and T["holm"][h])
    assert T["K20-H2"]["delta_requests_per100"] <= 0               # answer-first never asks more than cause-first
    assert "K20-H1" in rep["vqa_label"]["tests"] and rep["time_seconds"]["dau_total"] == pytest.approx(3.0)
    md = E.report_md(rep); assert "| blurred | Plain Qwen |" in md and "K20-H3" in md
    print(md)
    json.dumps(E.E19._jsonable(rep))


def test_stop_when_a_new_photo_is_missing(k20, tmp_path):
    import shutil
    d = tmp_path / "K20_outputs"; shutil.copytree(k20, d)
    j = json.load(open(d / "judge_partB_new.json")); json.dump(j[1:], open(d / "judge_partB_new.json", "w"))
    r = E.run_all(d, b=50)
    assert "stop" in r and "1 TEST question-versions" in r["stop"] and "STOPPED" in E.report_md(r)
