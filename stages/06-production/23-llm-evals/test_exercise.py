from helpers import load

ex = load(__file__)

import pytest

longest = lambda q, x, y: "tie" if len(x) == len(y) else "first" if len(x) > len(y) else "second"
lazy = lambda q, x, y: "first"


def test_consistent_judge():
    assert ex.verdict(longest, "q", "long one", "short") == "a"
    assert ex.verdict(longest, "q", "x", "short") == "b"


def test_position_bias_is_neutralised():
    assert ex.verdict(lazy, "q", "x", "y") == "tie"


def test_wilson():
    low, high = ex.wilson(12, 20)
    assert (low, high) == (pytest.approx(0.387, abs=1e-3), pytest.approx(0.781, abs=1e-3))
    assert ex.wilson(20, 20)[0] < 1
    assert ex.wilson(0, 0) == (0, 1)


def test_small_samples_do_not_crown_a_winner():
    cases = [("q", "aaa", "b")] * 12 + [("q", "a", "bbb")] * 8 + [("q", "a", "b")] * 5
    r = ex.compare(longest, cases)
    assert (r["a"], r["b"], r["tie"]) == (12, 8, 5)
    assert r["better"] is None
    assert ex.compare(longest, cases * 10)["better"] == "a"
    assert ex.compare(lazy, cases)["better"] is None
