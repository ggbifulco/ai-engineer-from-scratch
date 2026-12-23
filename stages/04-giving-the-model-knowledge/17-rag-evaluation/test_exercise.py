from helpers import load

ex = load(__file__)

import pytest

REL = {"a": 3, "b": 1}


def test_perfect_ranking_is_one():
    assert ex.ndcg(["a", "b", "x"], REL, 3) == pytest.approx(1)


def test_order_matters():
    assert ex.ndcg(["b", "a"], REL, 3) < 1
    assert ex.ndcg(["x", "a"], REL, 1) == 0


def test_missing_relevant_items_lower_the_score():
    assert ex.ndcg(["a"], {"a": 1, "b": 1}, 5) == pytest.approx(1 / (1 + 1 / 1.5849625), rel=1e-6)
    assert ex.ndcg(["a"], {}, 5) == 0


def test_abstention():
    r = ex.abstention([(True, True, True), (True, True, False), (True, False, False), (False, True, True), (False, False, False)])
    assert r == {"coverage": pytest.approx(2 / 3), "precision": pytest.approx(1 / 3), "silence": pytest.approx(1 / 2)}


def test_silent_system_has_no_precision():
    assert ex.abstention([(True, False, False)]) == {"coverage": 0, "precision": None, "silence": None}
