"""Fuse rankings, then collapse duplicates: reference solution"""
from collections import Counter, defaultdict


def fuse(rankings, weights=None, k=60):
    """Reciprocal rank fusion. rankings: lists of ids, best first; an id missing from a list adds nothing.

    Each id scores the sum of weight / (k + position), positions starting at 1.
    Return [(id, score)] by decreasing score, ties by id.
    """
    weights = weights or [1.0] * len(rankings)
    score = defaultdict(float)
    for ranking, w in zip(rankings, weights):
        for position, item in enumerate(ranking, 1):
            score[item] += w / (k + position)
    return sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))


def limit_per_document(results, document_of, per_document, n):
    """Walk the fused results and keep at most `per_document` passages per document, up to n ids."""
    used, kept = Counter(), []
    for item, _ in results:
        if len(kept) == n:
            break
        doc = document_of[item]
        if used[doc] < per_document:
            used[doc] += 1
            kept.append(item)
    return kept
