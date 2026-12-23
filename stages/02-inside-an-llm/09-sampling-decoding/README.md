[AI Engineer from scratch](../../../README.md) / [Inside an LLM](../README.md)

# From distribution to sentence

Temperature, top-p and min-p: the knobs between monotonous and unhinged.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 50 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/02-inside-an-llm/09-sampling-decoding/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ai-engineer/sampling-decoding)

## Why you need it

The model produces probabilities. You decide how to turn them into text, and the same network can sound like an accountant or a poet. Copying `temperature=0.7` from an example is also a choice, just not yours.

## How it works

- **Greedy**: always take the most likely. Repeatable, but on long text it tends to loop.
- **Temperature**: divide logits by *T*. Below 1 the distribution sharpens, above 1 it flattens.
- **Top-k**: keep only the best *k*. Simple, but *k* is fixed even when it should not be.
- **Top-p**: keep the smallest group covering a share *p* of the probability.
- **Min-p**: keep tokens whose probability exceeds a fraction of the best one. It holds up better at high temperature.

Order matters: usually temperature first, then the cut, then renormalise and draw.

## Build it

A complete sampler, tried on a confident and an uncertain distribution to see how the number of candidates adapts.

```python
import numpy as np
rng = np.random.default_rng(0)

def candidates(logits, temperature=1.0, top_k=None, top_p=None, min_p=None):
    z = np.asarray(logits, float) / temperature
    p = np.exp(z - z.max()); p /= p.sum()
    keep = np.ones_like(p, bool)
    order = p.argsort()[::-1]
    if top_k: keep[order[top_k:]] = False
    if top_p:
        before = p[order].cumsum() - p[order]      # mass already covered before each token
        keep[order[before >= top_p]] = False       # the best token always survives
    if min_p: keep &= p >= min_p * p.max()
    p = np.where(keep, p, 0)
    return p / p.sum()

def sample(logits, **kw):
    if kw.get("temperature") == 0: return int(np.argmax(logits))
    p = candidates(logits, **kw)
    return int(rng.choice(len(p), p=p))

sure   = np.log([0.90, 0.05, 0.02, 0.01, 0.01, 0.01])
unsure = np.log([0.22, 0.20, 0.18, 0.15, 0.13, 0.12])
for name, z in {"sure": sure, "unsure": unsure}.items():
    row = {k: int((candidates(z, **v) > 0).sum()) for k, v in
           {"top_k=3": dict(top_k=3), "top_p=.9": dict(top_p=.9), "min_p=.2": dict(min_p=.2)}.items()}
    print(f"{name:7s} surviving tokens {row}")

for t in (0.3, 1.0, 2.0):
    draws = [sample(sure, temperature=t) for _ in range(2000)]
    print(f"T={t}: best token chosen {np.mean(np.array(draws) == 0):.0%} of the time")
```

Run it: `python learn.py run 9`. On a laptop CPU it prints (times will differ):

```text
sure    surviving tokens {'top_k=3': 3, 'top_p=.9': 1, 'min_p=.2': 1}
unsure  surviving tokens {'top_k=3': 3, 'top_p=.9': 6, 'min_p=.2': 6}
T=0.3: best token chosen 100% of the time
T=1.0: best token chosen 91% of the time
T=2.0: best token chosen 58% of the time
```

## In production

Starting point: temperature 0 for extraction and classification, middling values for conversation, higher ones only to generate ideas you will filter later. Turn one knob at a time: temperature and top-p together step on each other. Some recent reasoning models restrict or ignore these parameters: check the documentation of yours.

## Where it breaks

- **Temperature 0 does not guarantee identical output.** Different batches and floating-point arithmetic can flip one token, and everything after it.
- **Using temperature against hallucinations.** A model that does not know the answer is wrong more confidently, not less often.
- **Repetition penalties on JSON or code.** They punish brackets and quotes, which must repeat.

## Exercise: Repetition penalty and beam search

Greedy decoding gets stuck in loops and misses better sentences that start with a slightly worse word. Fix the first with a repetition penalty, the second with beam search. Mind the sign: dividing a negative logit makes it **more** likely.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 9
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Plug the sampler into your mini GPT, or an open model. Generate 20 texts for each of four settings. **Done when** you measure repetition and variety (share of unique trigrams) and justify your chosen setting with those numbers.

## Check your understanding

**1. You need to extract the date from an invoice. Which setting?**

- **A.** Temperature 1.2
- **B.** Low temperature or greedy decoding
- **C.** Top-p 0.99 and temperature 1

<details>
<summary>Answer</summary>

**B.** There is only one right answer: variety is just noise.

</details>

**2. Top-p with p = 0.9 keeps…**

- **A.** the 9 best tokens
- **B.** tokens with probability above 0.9
- **C.** the smallest group of tokens covering 90% of the probability

<details>
<summary>Answer</summary>

**C.** The number of candidates adapts: few when the model is sure, many when it hesitates.

</details>

## Go deeper

- [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751)
- [Hugging Face: Generation strategies](https://huggingface.co/docs/transformers/generation_strategies)

---

[← 8. Train a small GPT](../08-mini-gpt/README.md) &nbsp;·&nbsp; [10. The prompt as a contract →](../../03-steering-the-model/10-prompt-contracts/README.md)
