"""Inject LoRA into any model: reference solution"""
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
        return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)


def inject(model, names, r=4, alpha=8):
    """Freeze the model, then replace in place each nn.Linear whose own name (last part of the path)
    is in `names` with LoRA(layer, r, alpha). Return how many were replaced.
    """
    for p in model.parameters():
        p.requires_grad = False
    targets = [(parent, name, child) for parent in list(model.modules()) for name, child in parent.named_children()
               if name in names and isinstance(child, nn.Linear)]
    for parent, name, child in targets:
        setattr(parent, name, LoRA(child, r, alpha))
    return len(targets)


def adapter_state(model):
    """Only the trainable tensors of the state dict: what you would save to disk."""
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v for k, v in model.state_dict().items() if k in trainable}


def labels_for(prompt_ids, answer_ids, length):
    """(input_ids, labels), both padded with 0 / -100 to `length`: the loss covers only the answer.
    Labels are aligned with the inputs (the model shifts them). Raise ValueError if it doesn't fit.
    """
    ids = prompt_ids + answer_ids
    if len(ids) > length:
        raise ValueError("example longer than the maximum length")
    pad = length - len(ids)
    return ids + [0] * pad, [-100] * len(prompt_ids) + answer_ids + [-100] * pad
