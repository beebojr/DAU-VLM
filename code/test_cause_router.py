import numpy as np

import cause_router as C


def test_policies_small_case():
    t = 0.5
    # 4 cases: (U shown, right shown, U clean, right clean, flagged, truly damaged)
    U = np.array([0.2, 0.8, 0.8, 0.9])
    R = np.array([False, True, False, False])
    Uc = np.array([0.1, 0.3, 0.9, 0.4])
    Rc = np.array([True, True, False, True])
    flag = np.array([True, False, True, False])
    dmg = np.array([True, True, False, True])
    out = C.decide(U, R, Uc, Rc, flag, dmg, t)
    # P2: accept only case 0 (wrong)
    assert list(out["P2"]["outcome"]) == [-1, 0, 0, 0]
    # RA: case0 accept shown (wrong); cases 1,2,3 unsure -> retake -> clean U: 0.3 ok right, 0.9 abstain, 0.4 ok right
    assert list(out["RA"]["outcome"]) == [-1, 1, 0, 1]
    assert list(out["RA"]["request"]) == [False, True, True, True]
    # RC1: flagged cases 0,2 -> retake: case0 clean 0.1 right; case2 clean 0.9 abstain; unflagged 1,3 -> P2 -> abstain
    assert list(out["RC1"]["outcome"]) == [1, 0, 0, 0]
    assert list(out["RC1"]["request"]) == [True, False, True, False]
    # RC2: flagged and unsure -> case2 only; case0 accepted from shown picture (wrong)
    assert list(out["RC2"]["outcome"]) == [-1, 0, 0, 0]
    # RO: truly damaged 0,1,3 -> retake: right, right, right; case2 not damaged -> P2 abstain
    assert list(out["RO"]["outcome"]) == [1, 1, 0, 1]
    assert list(out["P0"]["outcome"]) == [-1, 1, -1, -1]


def test_measures():
    o = np.array([1, -1, 0, 1]); rq = np.array([True, False, True, False])
    m = C.measures(o, rq)
    assert m["correct_per_100"] == 50.0 and abs(m["risk"] - 1 / 3) < 1e-12
    assert m["coverage"] == 0.75 and m["requests_per_100"] == 50.0
    assert m["yield"] == 0.5 and m["phi1"] == 0.25
