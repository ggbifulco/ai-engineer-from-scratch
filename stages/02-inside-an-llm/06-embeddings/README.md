[AI Engineer from scratch](../../../README.md) / [Inside an LLM](../README.md)

# Embeddings: meaning as position

From context to vectors, from similarity to semantic search.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 80 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/02-inside-an-llm/06-embeddings/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ai-engineer/embeddings)

## Why you need it

A computer sees "car" and "automobile" as two strings with nothing in common. An embedding places them close together in a space, and from then on searching by meaning, grouping similar tickets or finding duplicates become geometry problems.

## How it works

The principle is simple: words used in the same contexts have similar meanings. You can get there by counting who appears beside whom and compressing the table, or by training a network to predict context. Modern sentence models add **contrastive** training: pairs with the same meaning are pulled together, all others in the batch pushed apart.

Vectors are almost always compared with cosine similarity. The absolute value says little, the ranking is what counts: 0.62 can be an excellent match for one model and a poor one for another.

## Build it

Embeddings from scratch with counts, PMI (how much more often than chance two words co-occur) and SVD.

```python
import numpy as np, random
random.seed(0)

# A tiny synthetic language: animals and vehicles live in different contexts
animals, vehicles = ["cat", "dog", "horse"], ["car", "truck", "van"]
patterns = [("the {} eats food at home", animals), ("the {} sleeps near the fire", animals),
            ("the {} needs fuel and tyres", vehicles), ("the {} stops at the garage", vehicles)]
corpus = []
for _ in range(600):
    text, words = random.choice(patterns)
    corpus.append(text.format(random.choice(words)).split())

vocab = sorted({w for s in corpus for w in s}); ix = {w: i for i, w in enumerate(vocab)}
C = np.zeros((len(vocab), len(vocab)))
for s in corpus:
    for i, w in enumerate(s):
        for j in range(max(0, i - 3), min(len(s), i + 4)):
            if i != j: C[ix[w], ix[s[j]]] += 1

P = C / C.sum()
expected = P.sum(1, keepdims=True) @ P.sum(0, keepdims=True)
with np.errstate(divide="ignore"):
    ppmi = np.maximum(0, np.log(P / expected))       # keep only positive associations
U, S, _ = np.linalg.svd(ppmi)
E = U[:, :8] * S[:8] ** 0.5
E /= np.linalg.norm(E, axis=1, keepdims=True)        # unit length: dot product = cosine

def nearest(word, k=3):
    sims = E @ E[ix[word]]
    return [(vocab[i], round(float(sims[i]), 2)) for i in sims.argsort()[::-1] if vocab[i] != word][:k]

print("cat ->", nearest("cat", 2))
print("car ->", nearest("car", 2))
assert {w for w, _ in nearest("cat", 2)} == {"dog", "horse"}
```

Run it: `python learn.py run 6`. On a laptop CPU it prints (times will differ):

```text
cat -> [('dog', 0.99), ('horse', 0.98)]
car -> [('van', 1.0), ('truck', 1.0)]
```

## In production

Nobody trains embeddings from scratch for a product: you start from an existing model and evaluate it **on your own data**. Fifty question → correct document pairs are enough to choose between three models better than any public leaderboard. Also check supported language, maximum input length and required prefixes: some models want different instructions for queries and documents.

## Where it breaks

- **Silent truncation.** Beyond the maximum length the rest is ignored, with no warning.
- **Codes and proper names.** "Error E-4071" is almost invisible to an embedding. That is a job for lexical search.
- **Fixed thresholds.** A 0.8 cut-off copied from a tutorial means nothing for your model.

## Exercise: Search that does not repeat itself

Cosine search often returns five copies of the same answer. Write the search, then re-rank it with *maximal marginal relevance*: at each step pick the item that is relevant **and** different from those already chosen.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 6
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Collect 100 FAQs from a site you know and build semantic search with an open model. **Done when** you have 30 reworded questions with their expected answer and can say how often the right one lands in the top three.

## Check your understanding

**1. You switched embedding model. What about the vectors already indexed?**

- **A.** Keep them: the space is universal
- **B.** Normalise them
- **C.** Recompute them all

<details>
<summary>Answer</summary>

**C.** Each model has its own space: comparing vectors across models is meaningless.

</details>

**2. Why do 'raise the price' and 'cut the price' often land close together?**

- **A.** They appear in similar contexts
- **B.** They have the same length
- **C.** It is a database bug

<details>
<summary>Answer</summary>

**A.** Embeddings capture topic better than polarity. Telling them apart takes a reranker or a rule.

</details>

## Go deeper

- [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781)
- [Sentence Transformers documentation](https://www.sbert.net/)

---

[← 5. Tokenization: build a BPE](../05-tokenization-bpe/README.md) &nbsp;·&nbsp; [7. Attention, one tensor at a time →](../07-attention/README.md)
