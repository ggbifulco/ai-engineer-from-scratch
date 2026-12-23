from helpers import load

ex = load(__file__)

import math
import pytest

log = lambda *p: [math.log(x) if x else -math.inf for x in p]


def trap(seq):
    """Token 0 looks best at first, but token 1 leads to a better sentence. 2 is the end token."""
    return {(): log(0.55, 0.45, 0), (0,): log(0.4, 0.3, 0.3), (1,): log(0.05, 0.05, 0.9)}.get(seq, log(0.1, 0.1, 0.8))


def test_penalty_handles_both_signs():
    logits = [2.0, -2.0, 1.0]
    out = ex.penalise(logits, [0, 0, 1], 2.0)
    assert out == [1.0, -4.0, 1.0]
    assert logits == [2.0, -2.0, 1.0]


def test_width_one_is_greedy():
    assert ex.beam_search(trap, 1, 5, end=2)[0][0] == 0


def test_wider_beam_finds_the_better_sentence():
    seq, score = ex.beam_search(trap, 3, 5, end=2)
    assert seq == (1, 2)
    assert score == pytest.approx(math.log(0.45 * 0.9))


def test_stops_at_max_len():
    never_ends = lambda seq: log(0.6, 0.4, 0)
    assert ex.beam_search(never_ends, 2, 4, end=2)[0] == (0, 0, 0, 0)
