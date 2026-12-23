"""A judge without a favourite side: reference solution"""
import math


def verdict(judge, question, a, b):
    """judge(question, first, second) returns "first", "second" or "tie".

    Ask in both orders and return "a", "b" or "tie" (also when the two answers contradict each other).
    """
    one = {"first": "a", "second": "b"}.get(judge(question, a, b), "tie")
    two = {"first": "b", "second": "a"}.get(judge(question, b, a), "tie")
    return one if one == two else "tie"


def wilson(wins, n, z=1.96):
    """95% Wilson interval (low, high) for a proportion; (0, 1) when n is 0.

    centre = (p + z²/2n) / (1 + z²/n),  half = z / (1 + z²/n) * sqrt(p(1-p)/n + z²/4n²)
    """
    if n == 0:
        return 0.0, 1.0
    p, d = wins / n, 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z / d * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return centre - half, centre + half


def compare(judge, cases):
    """cases: [(question, answer_a, answer_b)]. Ties are left out of the win rate.

    Return {"a", "b", "tie": counts, "interval": wilson of a's wins, "better": "a" | "b" | None}:
    a side is better only if 0.5 is outside the interval.
    """
    count = {"a": 0, "b": 0, "tie": 0}
    for q, a, b in cases:
        count[verdict(judge, q, a, b)] += 1
    low, high = wilson(count["a"], count["a"] + count["b"])
    return {**count, "interval": (low, high), "better": "a" if low > 0.5 else "b" if high < 0.5 else None}
