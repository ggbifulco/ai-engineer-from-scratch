"""Inject LoRA into any model

Instructions in README.md. Check your work with: python learn.py check 24
"""
import math

import torch
from torch import nn


class LoRA(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        """base(x) + scale * x Aᵀ Bᵀ"""
        raise NotImplementedError("your turn")


def inject(model, names, r=4, alpha=8):
    """Freeze the model, then replace in place each nn.Linear whose own name (last part of the path)
    is in `names` with LoRA(layer, r, alpha). Return how many were replaced.
    """
    raise NotImplementedError("your turn")


def adapter_state(model):
    """Only the trainable tensors of the state dict: what you would save to disk."""
    raise NotImplementedError("your turn")


def labels_for(prompt_ids, answer_ids, length):
    """(input_ids, labels), both padded with 0 / -100 to `length`: the loss covers only the answer.
    Labels are aligned with the inputs (the model shifts them). Raise ValueError if it doesn't fit.
    """
    raise NotImplementedError("your turn")
