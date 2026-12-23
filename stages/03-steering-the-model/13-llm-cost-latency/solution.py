"""The price of a correct answer: reference solution"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Model:
    name: str
    price_in: float   # per million tokens
    price_out: float  # per million tokens
    success: float    # share of cases solved in one call


def call_cost(model, tokens_in, tokens_out, cached=0, cache_discount=0.9):
    """Cost of one call. `cached` of the input tokens cost (1 - cache_discount) of the normal price."""
    billed = tokens_in - cached * cache_discount
    return (billed * model.price_in + tokens_out * model.price_out) / 1e6


def resolved_cost(model, cost, human_cost, attempts=1):
    """Expected cost of one case: independent calls until success, at most `attempts`,
    then a person solves it for human_cost. A success ends the case at once.
    """
    fail = 1 - model.success
    calls = sum(fail ** i for i in range(attempts))
    return calls * cost + fail ** attempts * human_cost


def cascade_cost(small_cost, large_cost, escalated):
    """Average cost when every case tries the small model and a share `escalated` also goes to the large one."""
    return small_cost + escalated * large_cost


def break_even_escalation(small_cost, large_cost):
    """Largest share of escalations for which the cascade is not dearer than always using the large model."""
    return max(0.0, 1 - small_cost / large_cost)
