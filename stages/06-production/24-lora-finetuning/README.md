[AI Engineer from scratch](../../../README.md) / [Production](../README.md)

# Fine-tuning with LoRA

When training makes sense, and how to do it touching under 1% of the weights.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 90 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/06-production/24-lora-finetuning/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ai-engineer/lora-finetuning)

## Why you need it

Fine-tuning is often the first idea and should be the third. A careful prompt and retrieval come first. It becomes right when you want consistent **behaviour** that instructions cannot obtain, or when a small specialised model can replace a large one at a fraction of the cost.

## How it works

Training all the weights of a large model takes a lot of memory and risks making it forget what it knew. **LoRA** freezes the original weights `W` and learns a low-rank correction: `W + (α/r) · B·A`, with thin `A` and `B`. A 4096×4096 matrix has 16.7 million parameters; at rank 8 you train 65 thousand.

**QLoRA** goes further: it keeps the frozen weights at 4 bits and trains only the adapters in normal precision. At the end you can merge the correction into the weights, or keep it apart and load one per customer.

## Build it

LoRA from scratch on a small network: we train it on one task, then adapt it to a new one touching few parameters.

```python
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
```

On a network this small the trained share is still noticeable. On an LLM, where matrices are huge, it falls below one per cent.

Run it: `python learn.py run 24`. On a laptop CPU it prints (times will differ):

```text
trainable: 2116 of 18817 (11.2%)
error on the new task: 0.1201 -> 0.0124
```

## In production

Data quality matters more than hyperparameters: 500 hand-reviewed examples beat 20,000 generated and never read. Use **the same chat template** in training and production. Evaluate two things: the new task and a sample of old ones, to notice what the model forgot. To teach preferences ("this answer is better than that one") the next step is DPO.

## Where it breaks

- **Loss computed on the prompt too.** The model learns to imitate questions. Mask the user tokens.
- **No end-of-sequence token in the data.** The model never stops writing.
- **No comparison with the base model and a good prompt.** Two weeks later you find that was enough.

## Exercise: Inject LoRA into any model

Do what the PEFT libraries do: walk through a model, replace the chosen linear layers, freeze everything else and save only the adapters. And build the labels so the model learns the **answer**, not the prompt.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 24
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Adapt a small open model to a classification or rewriting task with at least 300 examples. **Done when** you compare three columns (base with prompt, fine-tuned, large model) on quality and cost and write which you would use and why.

## Check your understanding

**1. The model must know prices updated daily. What do you use?**

- **A.** A nightly fine-tune
- **B.** Retrieval or a tool call
- **C.** A longer prompt with every price ever

<details>
<summary>Answer</summary>

**B.** Fine-tuning teaches behaviour; changing facts should be read at request time.

</details>

**2. Why does matrix B start at zero in LoRA?**

- **A.** So the model starts out identical to the original
- **B.** To save memory
- **C.** Historical accident

<details>
<summary>Answer</summary>

**A.** B·A = 0: training starts from known behaviour.

</details>

## Go deeper

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
- [Hugging Face PEFT](https://huggingface.co/docs/peft)

---

[← 23. Evaluating LLM applications](../23-llm-evals/README.md) &nbsp;·&nbsp; [25. Quantization: the same weights in fewer bits →](../25-quantization/README.md)
