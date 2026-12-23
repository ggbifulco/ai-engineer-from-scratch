"""Targets, padding and an honest loss

Instructions in README.md. Check your work with: python learn.py check 8
"""
import torch
from torch.nn import functional as F


def windows(data, block, starts):
    """data: 1-D LongTensor. For each start return x = block tokens and y = the same shifted by one.

    Returns x, y with shape (len(starts), block). Raise ValueError if a window would run past the end.
    """
    raise NotImplementedError("your turn")


def pad_batch(sequences, pad):
    """Lists of ids of different length -> (x, y) for next-token prediction, padded on the right.

    A sequence of n tokens gives n - 1 predictions. Padded targets are -100.
    """
    raise NotImplementedError("your turn")


def lm_loss(logits, y):
    """Mean cross-entropy over the real targets of the whole batch. logits (B, T, V), y (B, T)."""
    raise NotImplementedError("your turn")
