from helpers import load

ex = load(__file__)

import numpy as np

DOCS = np.array([[1, 0, 0], [0.99, 0.05, 0], [0.98, 0.06, 0], [0.7, 0, 0.7], [0, 1, 0]], float)
Q = np.array([1, 0, 0.1])


def test_length_does_not_matter():
    assert list(ex.search(Q, DOCS, 3)) == list(ex.search(Q * 7, DOCS * np.arange(1, 6)[:, None], 3))


def test_zero_vector_is_not_nan():
    assert not np.isnan(ex.normalise(np.zeros((2, 3)))).any()


def test_search_order():
    assert ex.search(Q, DOCS, 1)[0] == 0


def test_mmr_avoids_near_duplicates():
    assert set(ex.search(Q, DOCS, 2)) == {0, 1}
    assert ex.mmr(Q, DOCS, 2, trade_off=0.5) == [0, 3]


def test_mmr_with_full_relevance_is_plain_search():
    assert ex.mmr(Q, DOCS, 4, trade_off=1.0) == list(ex.search(Q, DOCS, 4))
    assert len(set(ex.mmr(Q, DOCS, 99))) == len(DOCS)
