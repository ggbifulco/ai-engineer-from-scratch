"""Search that does not repeat itself: reference solution"""
import numpy as np


def normalise(X, eps=1e-12):
    """Unit-length rows; an all-zero row stays zero instead of becoming NaN."""
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), eps)


def search(query, docs, k):
    """Indices of the k documents with the highest cosine similarity, best first."""
    return (-(normalise(docs) @ normalise(query))).argsort(kind="stable")[:k]


def mmr(query, docs, k, trade_off=0.5):
    """Pick k documents one at a time, maximising
    trade_off * sim(query, d) - (1 - trade_off) * max sim(d, already chosen).
    The first pick is the most relevant document. Return a list of indices.
    """
    D = normalise(docs)
    relevance, between = D @ normalise(query), D @ D.T
    chosen = []
    for _ in range(min(k, len(docs))):
        redundancy = between[:, chosen].max(1) if chosen else np.zeros(len(docs))
        score = trade_off * relevance - (1 - trade_off) * redundancy if chosen else relevance.copy()
        score[chosen] = -np.inf
        chosen.append(int(score.argmax()))
    return chosen
