import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ql_eval as Q  # noqa: E402


def test_auc_basic():
    assert Q.auc([1, 2, 3, 4], [0, 0, 1, 1]) == 1.0
    assert Q.auc([1, 1, 1, 1], [0, 1, 0, 1]) == 0.5
    assert Q.auc([1, 2], [1, 1]) is None


def test_photos_load():
    p = Q.load_photos()
    assert len(p) == 1635 and all(len(v["x"]) == 5 for v in p.values())


def _fake_labels(photos, tmp, flip=False, keep=1.0):
    rng = np.random.default_rng(0)
    items = []
    for i, (q, v) in enumerate(sorted(photos.items())):
        if rng.random() > keep:
            continue
        un = v["category"] == "unanswerable"
        if flip:
            un = not un
        items.append({"image": q + ".jpg", "unrecognizable": int(4 if un else 0),
                      "flaws": {"BLR": int(rng.integers(0, 6)), "BRT": 0, "DRK": int(rng.integers(0, 3)), "FRM": 0,
                                "NON": 0, "OBS": 0, "OTH": 0, "ROT": 0}})
    (tmp / "val.json").write_text(json.dumps(items))
    return Q.load_labels(tmp)


def test_runs_and_stops(tmp_path):
    p = Q.load_photos()
    r = Q.evaluate(p, _fake_labels(p, tmp_path), b=50)
    assert r["stop"] is None and set(r["readings"]) and r["found_in_labels"] == 1635
    r2 = Q.evaluate(p, _fake_labels(p, tmp_path, flip=True), b=50)
    assert r2["stop"] and "names" in r2["stop"]
    r3 = Q.evaluate(p, _fake_labels(p, tmp_path, keep=0.5), b=50)
    assert r3["stop"] and "found" in r3["stop"]
