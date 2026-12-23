"""Fuse rankings, then collapse duplicates

Instructions in README.md. Check your work with: python learn.py check 15
"""
from collections import Counter, defaultdict


def fuse(rankings, weights=None, k=60):
    """Reciprocal rank fusion. rankings: lists of ids, best first; an id missing from a list adds nothing.

    Each id scores the sum of weight / (k + position), positions starting at 1.
    Return [(id, score)] by decreasing score, ties by id.
    """
    raise NotImplementedError("your turn")


def limit_per_document(results, document_of, per_document, n):
    """Walk the fused results and keep at most `per_document` passages per document, up to n ids."""
    raise NotImplementedError("your turn")
