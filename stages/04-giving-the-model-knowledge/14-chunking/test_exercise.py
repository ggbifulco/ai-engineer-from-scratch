from helpers import load

ex = load(__file__)

S = ["a b c", "d e f", "g h i", "j k l", "m n o"]  # three words each


def test_without_overlap():
    assert ex.chunk(S, 6) == [(0, 2), (2, 4), (4, 5)]


def test_with_overlap():
    assert ex.chunk(S, 6, overlap=3) == [(0, 2), (1, 3), (2, 4), (3, 5)]


def test_covers_everything_and_terminates():
    for size in range(1, 20):
        for overlap in range(0, 25):
            chunks = ex.chunk(S, size, overlap)
            assert {i for a, b in chunks for i in range(a, b)} == set(range(5))
            assert all(b2 > b1 for (_, b1), (_, b2) in zip(chunks, chunks[1:]))


def test_long_sentence_stands_alone():
    assert ex.chunk(["a", "b " * 50, "c"], 5, overlap=2) == [(0, 1), (1, 2), (2, 3)]
    assert ex.chunk([], 5) == []


def test_overlap_saves_answers_on_the_border():
    assert ex.best_chunk(ex.chunk(S, 6), [1, 2]) is None
    assert ex.best_chunk(ex.chunk(S, 6, overlap=3), [1, 2]) == 1
