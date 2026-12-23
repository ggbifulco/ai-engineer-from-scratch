from helpers import load

ex = load(__file__)

import pytest

small = ex.Model("small", 1.0, 5.0, 0.8)
large = ex.Model("large", 5.0, 25.0, 0.95)


def test_call_cost_and_cache():
    assert ex.call_cost(small, 10_000, 1_000) == pytest.approx(0.015)
    assert ex.call_cost(small, 10_000, 1_000, cached=8_000) == pytest.approx(0.0078)


def test_cheap_model_can_be_the_expensive_choice():
    a, b = (ex.call_cost(m, 10_000, 1_000) for m in (small, large))
    assert a < b
    assert ex.resolved_cost(small, a, human_cost=2.0) > ex.resolved_cost(large, b, human_cost=2.0)


def test_retries():
    assert ex.resolved_cost(small, 0.01, 1.0, attempts=2) == pytest.approx(0.01 * 1.2 + 0.04)
    sure = ex.Model("sure", 1, 1, 1.0)
    assert ex.resolved_cost(sure, 0.01, 99, attempts=5) == pytest.approx(0.01)


def test_break_even():
    share = ex.break_even_escalation(1.0, 5.0)
    assert share == pytest.approx(0.8)
    assert ex.cascade_cost(1.0, 5.0, share) == pytest.approx(5.0)
    assert ex.break_even_escalation(6.0, 5.0) == 0
