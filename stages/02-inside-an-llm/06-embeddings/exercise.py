"""Search that does not repeat itself

Instructions in README.md. Check your work with: python learn.py check 6
"""
import numpy as np


def normalise(X, eps=1e-12):
    """Unit-length rows; an all-zero row stays zero instead of becoming NaN."""
    raise NotImplementedError("your turn")


def search(query, docs, k):
    """Indices of the k documents with the highest cosine similarity, best first."""
    raise NotImplementedError("your turn")


def mmr(query, docs, k, trade_off=0.5):
    """Pick k documents one at a time, maximising
    trade_off * sim(query, d) - (1 - trade_off) * max sim(d, already chosen).
    The first pick is the most relevant document. Return a list of indices.
    """
    raise NotImplementedError("your turn")
