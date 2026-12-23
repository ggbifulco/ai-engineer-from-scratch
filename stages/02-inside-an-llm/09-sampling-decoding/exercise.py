"""Repetition penalty and beam search

Instructions in README.md. Check your work with: python learn.py check 9
"""
import math


def penalise(logits, history, penalty):
    """New list where tokens already in history are less likely.

    Positive logits are divided by penalty, negative ones multiplied. Don't modify the input,
    and apply the penalty once however many times a token appeared.
    """
    raise NotImplementedError("your turn")


def beam_search(next_log_probs, width, max_len, end):
    """next_log_probs(tokens: tuple) -> list of log-probabilities for the next token.

    Keep the `width` best partial sequences at each step. A sequence that emits `end` is finished
    and keeps competing with its score unchanged. Stop at max_len tokens or when all the beams are finished.
    Return (tokens, total log-probability) with the highest total.
    """
    raise NotImplementedError("your turn")
