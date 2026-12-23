from helpers import load

ex = load(__file__)

import copy
import pytest
import torch
from torch import nn


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.query, self.other = nn.Linear(8, 8), nn.Linear(8, 8)
        self.block = nn.Sequential()
        self.block.add_module("query", nn.Linear(8, 8))

    def forward(self, x):
        return self.block(torch.relu(self.other(self.query(x))))


@pytest.fixture
def model():
    torch.manual_seed(0)
    return Tiny()


def test_starts_identical_to_the_base(model):
    x, before = torch.randn(3, 8), copy.deepcopy(model)
    assert ex.inject(model, {"query"}) == 2
    assert isinstance(model.block.query, ex.LoRA) and isinstance(model.other, nn.Linear)
    assert torch.allclose(model(x), before(x))


def test_only_the_adapters_train(model):
    ex.inject(model, {"query"}, r=2)
    state = ex.adapter_state(model)
    assert set(state) == {"query.A", "query.B", "block.query.A", "block.query.B"}
    assert sum(v.numel() for v in state.values()) == 4 * 2 * 8
    frozen = model.query.base.weight.clone()
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
    x = torch.randn(4, 8)
    before = model(x).detach()
    model(x).square().sum().backward()
    opt.step()
    assert torch.equal(model.query.base.weight, frozen)
    assert not torch.allclose(model(x), before)


def test_scale_is_applied(model):
    ex.inject(model, {"query"}, r=2, alpha=6)
    layer = model.query
    nn.init.ones_(layer.B)
    x = torch.randn(1, 8)
    assert torch.allclose(layer(x) - layer.base(x), 3 * (x @ layer.A.T @ layer.B.T), atol=1e-5)


def test_labels_cover_only_the_answer():
    assert ex.labels_for([1, 2, 3], [4, 5], 7) == ([1, 2, 3, 4, 5, 0, 0], [-100, -100, -100, 4, 5, -100, -100])
    with pytest.raises(ValueError):
        ex.labels_for([1, 2, 3], [4, 5], 4)
