from helpers import load

ex = load(__file__)

import pytest

LEXICAL, DENSE = ["a1", "a2", "b1"], ["b1", "c1", "a1"]
DOC = {"a1": "A", "a2": "A", "b1": "B", "c1": "C"}


def test_agreement_wins():
    fused = ex.fuse([LEXICAL, DENSE])
    assert {i for i, _ in fused[:2]} == {"a1", "b1"}
    assert dict(fused)["a1"] == pytest.approx(1 / 61 + 1 / 63)


def test_ties_are_deterministic():
    assert [i for i, _ in ex.fuse([["x"], ["b"]])] == ["b", "x"]


def test_weights():
    assert ex.fuse([LEXICAL, DENSE], [0.0, 1.0])[0][0] == "b1"
    assert ex.fuse([LEXICAL, DENSE], [1.0, 0.0])[0][0] == "a1"


def test_one_passage_per_document():
    results = [("a1", .9), ("a2", .8), ("b1", .7), ("c1", .6)]
    assert ex.limit_per_document(results, DOC, 1, 3) == ["a1", "b1", "c1"]
    assert ex.limit_per_document(results, DOC, 2, 3) == ["a1", "a2", "b1"]
    assert ex.limit_per_document(results, DOC, 1, 0) == []
