"""Freeze the E8 picture-damage detector (as used by the A-pilot) into JSON for K14.

  python code/freeze_detector.py results/innovation/frozen_detector.json

Trained exactly as cause_router.detector_calls: K11b features of D02 Part A items, Q.TRAIN_TAGS only.
Asserts that the frozen JSON reproduces the pipeline's predictions on every Part B picture used by the A-pilot.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cause_router as CR  # noqa: E402
import decision_policy as D  # noqa: E402
import innov_eval as E  # noqa: E402
import quality_v2 as Q  # noqa: E402
import run_decision as R  # noqa: E402


def fit():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    s, ra, rt, _, it = R.load_d02(E.K06B, E.K07, "lave")
    d = R.make(s, ra, rt, it, 10)
    A, Bt = D.split_ab(d.wrong.astype(int), D.SPLIT_SEED)
    rows = list(csv.DictReader(open(CR.K11B)))
    feat = {(int(r["item"]), r["tag"]): [float(r[k]) for k in Q.FEATURES] for r in rows}
    iA = [it[j] for j in A]; iB = [it[j] for j in Bt]
    Xa = np.array([feat[(i, t)] for i in iA for t in Q.TRAIN_TAGS])
    ya = [Q.EDITS[t][0] for i in iA for t in Q.TRAIN_TAGS]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(Xa, ya)
    sc, lr = clf.steps[0][1], clf.steps[1][1]
    fz = {"features": Q.FEATURES, "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
          "classes": lr.classes_.tolist(), "coef": lr.coef_.tolist(), "intercept": lr.intercept_.tolist(),
          "source": "E8 detector: K11b features, D02 Part A (seed 20261027), TRAIN_TAGS; as cause_router.detector_calls"}
    return fz, clf, feat, iB


def predict(fz, X):
    z = (np.asarray(X, float) - np.array(fz["mean"])) / np.array(fz["scale"])
    return np.array(fz["classes"])[np.argmax(z @ np.array(fz["coef"]).T + np.array(fz["intercept"]), 1)]


if __name__ == "__main__":
    fz, clf, feat, iB = fit()
    tags = {"clean": "clean", **Q.K09_TAG}
    for c, t in tags.items():
        X = np.array([feat[(i, t)] for i in iB])
        assert (predict(fz, X) == clf.predict(X)).all(), c
    Path(sys.argv[1]).write_text(json.dumps(fz, indent=2))
    print("frozen detector written; matches pipeline on", len(iB), "x", len(tags), "pictures")
