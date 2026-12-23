"""Train a small GPT

A complete generative transformer in about 60 lines, from characters to sentences.
https://futureintelligence.space/academy/paths/ai-engineer/mini-gpt
"""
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
