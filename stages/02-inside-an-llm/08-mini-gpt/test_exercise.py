from helpers import load

ex = load(__file__)

import pytest
import torch


def test_targets_are_the_next_token():
    x, y = ex.windows(torch.arange(20), 5, [0, 14])
    assert x.tolist() == [[0, 1, 2, 3, 4], [14, 15, 16, 17, 18]]
    assert (y == x + 1).all()


def test_last_window_is_checked():
    with pytest.raises(ValueError):
        ex.windows(torch.arange(20), 5, [15])


def test_padding():
    x, y = ex.pad_batch([[5, 6, 7, 8], [9, 4]], pad=0)
    assert x.tolist() == [[5, 6, 7], [9, 0, 0]]
    assert y.tolist() == [[6, 7, 8], [4, -100, -100]]


def test_loss_ignores_padding_and_averages_over_tokens():
    torch.manual_seed(0)
    x, y = ex.pad_batch([[1, 2, 3, 4, 5], [6, 7]], pad=0)
    logits = torch.randn(2, 4, 10)
    manual = [-logits[b, t].log_softmax(-1)[y[b, t]] for b in range(2) for t in range(4) if y[b, t] != -100]
    assert len(manual) == 5
    assert torch.allclose(ex.lm_loss(logits, y), torch.stack(manual).mean())
    logits[1, 2:] = 1e4 * torch.randn(2, 10)
    assert torch.allclose(ex.lm_loss(logits, y), torch.stack(manual).mean())
