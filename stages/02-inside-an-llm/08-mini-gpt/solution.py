"""Targets, padding and an honest loss: reference solution"""
import torch
from torch.nn import functional as F


def windows(data, block, starts):
    """data: 1-D LongTensor. For each start return x = block tokens and y = the same shifted by one.

    Returns x, y with shape (len(starts), block). Raise ValueError if a window would run past the end.
    """
    if max(starts) + block + 1 > len(data):
        raise ValueError("window past the end of the data")
    x = torch.stack([data[s:s + block] for s in starts])
    y = torch.stack([data[s + 1:s + block + 1] for s in starts])
    return x, y


def pad_batch(sequences, pad):
    """Lists of ids of different length -> (x, y) for next-token prediction, padded on the right.

    A sequence of n tokens gives n - 1 predictions. Padded targets are -100.
    """
    longest = max(len(s) for s in sequences) - 1
    x = torch.full((len(sequences), longest), pad)
    y = torch.full((len(sequences), longest), -100)
    for i, s in enumerate(sequences):
        x[i, :len(s) - 1] = torch.tensor(s[:-1])
        y[i, :len(s) - 1] = torch.tensor(s[1:])
    return x, y


def lm_loss(logits, y):
    """Mean cross-entropy over the real targets of the whole batch. logits (B, T, V), y (B, T)."""
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100)
