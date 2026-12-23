"""nDCG and the cost of silence

Instructions in README.md. Check your work with: python learn.py check 17
"""
import math


def ndcg(ranking, relevance, k):
    """ranking: ids, best first. relevance: dict id -> grade (missing means 0).

    DCG = sum of (2**grade - 1) / log2(position + 1), positions from 1, over the first k.
    Divide by the DCG of the best possible ranking; return 0 if nothing is relevant.
    """
    raise NotImplementedError("your turn")


def abstention(cases):
    """cases: [(answerable, answered, correct)] booleans.

    Return a dict with
    - coverage: answerable questions that got an answer / answerable
    - precision: correct answers / all the answers given (an answer to an unanswerable question is wrong)
    - silence: unanswerable questions left unanswered / unanswerable
    A ratio with nothing in the denominator is None.
    """
    raise NotImplementedError("your turn")
