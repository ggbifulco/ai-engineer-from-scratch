"""nDCG and the cost of silence: reference solution"""
import math


def ndcg(ranking, relevance, k):
    """ranking: ids, best first. relevance: dict id -> grade (missing means 0).

    DCG = sum of (2**grade - 1) / log2(position + 1), positions from 1, over the first k.
    Divide by the DCG of the best possible ranking; return 0 if nothing is relevant.
    """
    def dcg(grades):
        return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(grades[:k]))
    ideal = dcg(sorted(relevance.values(), reverse=True))
    return dcg([relevance.get(r, 0) for r in ranking]) / ideal if ideal else 0.0


def abstention(cases):
    """cases: [(answerable, answered, correct)] booleans.

    Return a dict with
    - coverage: answerable questions that got an answer / answerable
    - precision: correct answers / all the answers given (an answer to an unanswerable question is wrong)
    - silence: unanswerable questions left unanswered / unanswerable
    A ratio with nothing in the denominator is None.
    """
    share = lambda values: sum(values) / len(values) if values else None
    return {
        "coverage": share([answered for can, answered, _ in cases if can]),
        "precision": share([ok and can for can, answered, ok in cases if answered]),
        "silence": share([not answered for can, answered, _ in cases if not can]),
    }
