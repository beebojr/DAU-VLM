import hand_check_eval as H


def _key():
    k = []
    for n in range(1, 21):
        dis = n <= 10
        k.append({"row": n, "stratum": "disagree" if dis else "agree",
                  "lave_right": 1 if (dis or n % 2) else 0, "vqa_right": 0 if dis else (1 if n % 2 else 0)})
    return k


def test_human_agrees_with_lave():
    key = _key()
    marks = {int(k["row"]): ("right" if k["lave_right"] else "wrong") for k in key}
    marks[20] = "unsure"
    r = H.score(marks, key, b=200)
    assert r["lave"]["weighted_agreement"] == 1.0 and r["vqa"]["on_disagreements"] == 0.0
    assert r["n_unsure"] == 1 and r["n_marked"] == 19
    assert r["decision"].startswith("LAVE stays primary")


def test_human_agrees_with_vqa():
    key = _key()
    marks = {int(k["row"]): ("right" if k["vqa_right"] else "wrong") for k in key}
    r = H.score(marks, key, b=200)
    assert r["vqa"]["weighted_agreement"] == 1.0 and r["decision"].startswith("LAVE and VQA")
    assert "Part H" in H.report(r)
