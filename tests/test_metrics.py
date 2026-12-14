import random

import pytest

from src.contracts import NUMERIC
from src.metrics import decompose, pair_agreement, score, summarize

def rows(pairs):
    return [{"O": o, "Y": y} for o, y in pairs]

def test_pair_agreement():
    assert pair_agreement(["1", "1", "2"]) == pytest.approx(1 / 3)
    assert pair_agreement(["1", None, "1"]) == 1.0 #invalid proposals are excluded
    assert pair_agreement(["1", None]) is None

def test_score():
    res = score({"final_answer": "5", "worker_answers": ["4", None, "6"]}, {"gold": "6"}, NUMERIC)
    assert (res["Y"], res["O"], res["worker_correct"]) == (0, 1, [0, 0, 1])

def test_summarize_transfer_masses():
    s = summarize(rows([(1, 1), (1, 1), (1, 0), (0, 1), (0, 0)]))
    assert s["O"] == pytest.approx(0.6) and s["Y"] == pytest.approx(0.6)
    assert s["loss"] == pytest.approx(0.2) and s["recovery"] == pytest.approx(0.2)
    assert s["s"] == pytest.approx(2 / 3) and s["g"] == pytest.approx(0.5)

def test_identities_close_on_random_data():
    rng = random.Random(0)
    for _ in range(50):
        a, b = (summarize(rows([(rng.randint(0, 1), rng.randint(0, 1)) for _ in range(40)]))
                for _ in range(2))
        for x in (a, b):
            assert x["Y"] - x["O"] == pytest.approx(x["recovery"] - x["loss"])      #Eq. 3
            assert x["Y"] == pytest.approx(x["g"] + x["v"] * x["O"])                #Eq. 5
        d = decompose(a, b)
        assert d["dY"] == pytest.approx(d["E"] + d["I"])                            #Eq. 6

def test_undefined_rates():
    a = summarize(rows([(1, 1), (1, 0)])) #every item covered, so g is undefined
    b = summarize(rows([(1, 1), (0, 0)]))
    assert a["g"] is None and a["v"] is None
    d = decompose(a, b)
    assert d["E"] is None and d["I"] is None and d["dY"] == pytest.approx(0.0)
