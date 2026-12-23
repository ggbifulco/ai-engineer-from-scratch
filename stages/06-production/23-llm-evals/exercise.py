"""A judge without a favourite side

Instructions in README.md. Check your work with: python learn.py check 23
"""
import math


def verdict(judge, question, a, b):
    """judge(question, first, second) returns "first", "second" or "tie".

    Ask in both orders and return "a", "b" or "tie" (also when the two answers contradict each other).
    """
    raise NotImplementedError("your turn")


def wilson(wins, n, z=1.96):
    """95% Wilson interval (low, high) for a proportion; (0, 1) when n is 0.

    centre = (p + z²/2n) / (1 + z²/n),  half = z / (1 + z²/n) * sqrt(p(1-p)/n + z²/4n²)
    """
    raise NotImplementedError("your turn")


def compare(judge, cases):
    """cases: [(question, answer_a, answer_b)]. Ties are left out of the win rate.

    Return {"a", "b", "tie": counts, "interval": wilson of a's wins, "better": "a" | "b" | None}:
    a side is better only if 0.5 is outside the interval.
    """
    raise NotImplementedError("your turn")
