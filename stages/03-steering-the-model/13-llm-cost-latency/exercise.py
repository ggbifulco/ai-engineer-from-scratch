"""The price of a correct answer

Instructions in README.md. Check your work with: python learn.py check 13
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Model:
    name: str
    price_in: float   # per million tokens
    price_out: float  # per million tokens
    success: float    # share of cases solved in one call


def call_cost(model, tokens_in, tokens_out, cached=0, cache_discount=0.9):
    """Cost of one call. `cached` of the input tokens cost (1 - cache_discount) of the normal price."""
    raise NotImplementedError("your turn")


def resolved_cost(model, cost, human_cost, attempts=1):
    """Expected cost of one case: independent calls until success, at most `attempts`,
    then a person solves it for human_cost. A success ends the case at once.
    """
    raise NotImplementedError("your turn")


def cascade_cost(small_cost, large_cost, escalated):
    """Average cost when every case tries the small model and a share `escalated` also goes to the large one."""
    raise NotImplementedError("your turn")


def break_even_escalation(small_cost, large_cost):
    """Largest share of escalations for which the cascade is not dearer than always using the large model."""
    raise NotImplementedError("your turn")
