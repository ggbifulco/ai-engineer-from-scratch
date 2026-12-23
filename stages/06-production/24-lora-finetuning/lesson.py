"""Fine-tuning with LoRA

When training makes sense, and how to do it touching under 1% of the weights.
https://futureintelligence.space/academy/paths/ai-engineer/lora-finetuning
"""
import copy, torch
from torch import nn
torch.manual_seed(0)

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=4, alpha=8):
        super().__init__()
        self.base = base
        for p in base.parameters(): p.requires_grad = False
        self.A = nn.Parameter(torch.randn(r, base.in_features) / r ** 0.5)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))    # zero: start as the original
        self.scale = alpha / r
    def forward(self, x): return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale
    def merge(self):
        out = copy.deepcopy(self.base)
        out.weight.data += self.scale * self.B @ self.A
        return out

def fit(model, X, y, steps, lr):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    for _ in range(steps):
        opt.zero_grad(); loss = nn.functional.mse_loss(model(X), y); loss.backward(); opt.step()
    return sum(p.numel() for p in params)

X = torch.randn(2000, 16); w = torch.randn(16, 1)
task_a = torch.sin(X @ w)
task_b = torch.sin(X @ w + 0.5 * X[:, :1])                  # a related, shifted task

base = nn.Sequential(nn.Linear(16, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 1))
full = fit(base, X, task_a, 1500, 3e-3)
mse = lambda m: nn.functional.mse_loss(m(X), task_b).item()

lora = copy.deepcopy(base)
for i in (0, 2, 4): lora[i] = LoRALinear(lora[i])
assert torch.allclose(lora(X), base(X))                     # untouched before training
before = mse(lora)
trained = fit(lora, X, task_b, 1500, 3e-3)
merged = nn.Sequential(*[m.merge() if isinstance(m, LoRALinear) else m for m in lora])
assert torch.allclose(merged(X), lora(X), atol=1e-4)
print(f"trainable: {trained} of {full} ({trained / full:.1%})")
print(f"error on the new task: {before:.4f} -> {mse(lora):.4f}")
