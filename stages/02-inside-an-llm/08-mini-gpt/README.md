[AI Engineer from scratch](../../../README.md) / [Inside an LLM](../README.md)

# Train a small GPT

A complete generative transformer in about 60 lines, from characters to sentences.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 120 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/02-inside-an-llm/08-mini-gpt/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ai-engineer/mini-gpt)

## Why you need it

Using an LLM without ever having seen one being born leaves a blind spot: you cannot tell what lives in the model from what lives in the product around it. A tiny GPT has the same structure as a huge one. What changes is data, scale and refinement.

## How it works

A GPT is a stack of identical blocks. Each block does two things: **attention**, to exchange information between positions, and a **feed-forward network**, to process each position on its own. There is a normalisation before each and a residual connection around each.

At the input, ids become vectors and position is added. At the output, a linear layer gives a score for every vocabulary entry. The loss is the usual cross-entropy, with the text shifted by one.

## Build it

A very simple artificial language lets us check within a minute on CPU that the model learnt the rule: each object has its own colour.

```python
import torch, random
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); random.seed(0)

facts = {"sky": "blue", "grass": "green", "snow": "white", "coal": "black"}
text = "".join(f"the {o} is {c}.\n" for o, c in random.choices(list(facts.items()), k=3000))
chars = sorted(set(text)); stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text])
T, D = 48, 64                                       # context length, model width

class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h, self.qkv, self.out = heads, nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = (t.view(B, N, self.h, -1).transpose(1, 2) for t in self.qkv(self.n1(x)).chunk(3, -1))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(a.transpose(1, 2).reshape(B, N, C))
        return x + self.mlp(self.n2(x))

class GPT(nn.Module):
    def __init__(self, vocab, layers=2, heads=4):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, D), nn.Embedding(T, D)
        self.blocks = nn.Sequential(*[Block(D, heads) for _ in range(layers)])
        self.norm, self.head = nn.LayerNorm(D), nn.Linear(D, vocab, bias=False)

    def forward(self, ids):
        x = self.tok(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))
        return self.head(self.norm(self.blocks(x)))

    @torch.inference_mode()
    def generate(self, prompt, n):
        ids = torch.tensor([[stoi[c] for c in prompt]])
        for _ in range(n):
            ids = torch.cat([ids, self(ids[:, -T:])[:, -1].argmax(-1, keepdim=True)], 1)
        return "".join(chars[i] for i in ids[0])

model = GPT(len(chars))
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
for step in range(301):
    i = torch.randint(0, len(data) - T - 1, (32,)).tolist()
    x = torch.stack([data[j:j + T] for j in i])
    y = torch.stack([data[j + 1:j + T + 1] for j in i])     # same text, shifted by one
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 100 == 0: print(step, round(loss.item(), 3))

for obj in facts:
    print(repr(model.generate(f"the {obj} is ", 6)))
```

The loss does not reach zero: which object opens the next sentence is truly random. That remainder is entropy in the data, not a flaw in the model.

Run it: `python learn.py run 8`. On a laptop CPU it prints (times will differ):

```text
0 3.087
100 0.124
200 0.11
300 0.103
'the sky is blue.\n'
'the grass is green.'
'the snow is white.'
'the coal is black.'
```

## In production

Three stages separate this model from an assistant: **pre-training** on enormous amounts of text, **instruction tuning** on examples of requests and answers, **alignment** with human preferences or verifiable rewards. Recent architectures change details (RMSNorm, RoPE, SwiGLU, mixture of experts) but the skeleton is the one you have just written.

## Where it breaks

- **Targets not shifted.** If `y` equals `x`, the loss hits zero in a few steps and the model repeats the last character.
- **Context overrun.** Beyond `T` positions the positional embeddings do not exist: you must crop, as `ids[:, -T:]` does.
- **Judging by loss alone.** A memorising model has a gorgeous loss. Hold out text it never sees.

## Exercise: Targets, padding and an honest loss

Most first GPTs that "learn suspiciously fast" have a shift error: the model sees the token it must predict. Build the batches, then a loss that ignores padding and averages over tokens, not over sequences.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 8
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Replace characters with your own BPE and train on the works of a public-domain author. **Done when** validation loss falls for at least half of training and you can show how the generated style changes at 500, 2,000 and 5,000 steps.

## Check your understanding

**1. What does a GPT predict during training?**

- **A.** Only the last token of the sequence
- **B.** The class of the document
- **C.** The next token at every position, in parallel

<details>
<summary>Answer</summary>

**C.** A 1,000-token sequence yields 1,000 examples in one pass.

</details>

**2. What are residual connections for?**

- **A.** They give the gradient a direct route through the layers
- **B.** They cut parameters
- **C.** They replace the causal mask

<details>
<summary>Answer</summary>

**A.** Each block adds a correction instead of rewriting everything.

</details>

## Go deeper

- [Andrej Karpathy: nanoGPT](https://github.com/karpathy/nanoGPT)
- [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY)

---

[← 7. Attention, one tensor at a time](../07-attention/README.md) &nbsp;·&nbsp; [9. From distribution to sentence →](../09-sampling-decoding/README.md)
