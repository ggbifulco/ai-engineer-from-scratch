"""Repetition penalty and beam search: reference solution"""
import math


def penalise(logits, history, penalty):
    """New list where tokens already in history are less likely.

    Positive logits are divided by penalty, negative ones multiplied. Don't modify the input,
    and apply the penalty once however many times a token appeared.
    """
    out = list(logits)
    for t in set(history):
        out[t] = out[t] / penalty if out[t] > 0 else out[t] * penalty
    return out


def beam_search(next_log_probs, width, max_len, end):
    """next_log_probs(tokens: tuple) -> list of log-probabilities for the next token.

    Keep the `width` best partial sequences at each step. A sequence that emits `end` is finished
    and keeps competing with its score unchanged. Stop at max_len tokens or when all the beams are finished.
    Return (tokens, total log-probability) with the highest total.
    """
    beams = [((), 0.0)]
    for _ in range(max_len):
        if all(seq and seq[-1] == end for seq, _ in beams):
            break
        candidates = []
        for seq, score in beams:
            if seq and seq[-1] == end:
                candidates.append((seq, score))
                continue
            candidates += [(seq + (t,), score + lp) for t, lp in enumerate(next_log_probs(seq)) if lp > -math.inf]
        beams = sorted(candidates, key=lambda c: -c[1])[:width]
    return beams[0]
