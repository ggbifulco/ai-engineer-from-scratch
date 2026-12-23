"""Evaluating LLM applications

Code checks, calibrated judges and comparisons that hold up.
https://futureintelligence.space/academy/paths/ai-engineer/llm-evals
"""
from math import comb

def agreement(human, judge): return sum(h == j for h, j in zip(human, judge)) / len(human)
def kappa(human, judge):
    po, n = agreement(human, judge), len(human)
    pe = sum((human.count(c) / n) * (judge.count(c) / n) for c in {0, 1})
    return (po - pe) / (1 - pe) if pe < 1 else 0.0

human = [1] * 90 + [0] * 10                      # 10 bad answers out of 100
lazy  = [1] * 100                                # approves everything
sharp = [1] * 83 + [0] * 7 + [0] * 7 + [1] * 3   # some false alarms, catches 7 of 10
for name, j in {"lazy": lazy, "sharp": sharp}.items():
    caught = sum(h == 0 and x == 0 for h, x in zip(human, j)) / 10
    print(f"{name:5s} agreement {agreement(human, j):.0%}  kappa {kappa(human, j):.2f}  bad answers caught {caught:.0%}")

def sign_test(old, new):
    """Paired comparison on the same cases: only the cases that changed carry information."""
    wins = sum(n > o for o, n in zip(old, new)); losses = sum(n < o for o, n in zip(old, new))
    n = wins + losses
    p = min(1, 2 * sum(comb(n, k) for k in range(max(wins, losses), n + 1)) / 2 ** n) if n else 1
    return wins, losses, p

old = [1] * 70 + [0] * 30
print("small gain ", sign_test(old, [1] * 67 + [0] * 3 + [1] * 7 + [0] * 23))
print("solid gain ", sign_test(old, [1] * 68 + [0] * 2 + [1] * 14 + [0] * 16))
