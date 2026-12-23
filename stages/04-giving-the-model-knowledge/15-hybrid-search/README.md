[AI Engineer from scratch](../../../README.md) / [Giving the model knowledge](../README.md)

# Hybrid search and reranking

BM25 plus vectors plus a final re-ordering: each covers the other's blind spots.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 75 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/04-giving-the-model-knowledge/15-hybrid-search/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ai-engineer/hybrid-search)

## Why you need it

Embeddings understand that "I can't get in" is about login, but miss "ERR-4071". Keyword search does the opposite. Using only one means choosing which questions to fail.

## How it works

- **BM25** rewards rare terms found in the document, with diminishing returns for repeats and a length correction.
- **Dense search** compares embeddings and catches paraphrases and synonyms.
- **Reciprocal Rank Fusion** merges the rankings: each document gets `1 / (60 + rank)` from each list. Being decent in both beats being first in one and missing from the other.
- **Reranker**: a model that reads question and passage together and re-orders the few candidates left.

The pattern is a funnel: fast, broad methods first, slow and precise ones after.

## Build it

BM25 and fusion from scratch. For the dense side a small concept dictionary stands in for a real model, so the example runs without downloads.

```python
import math, re
from collections import Counter
import numpy as np

docs = ["Reset your password from the login page",
        "Error ERR-4071 means the payment card was declined",
        "How to change the shipping address of an order",
        "Refunds are issued to the original card within 5 days",
        "Two-factor sign in protects your account"]
tok = lambda s: re.findall(r"[a-z0-9-]+", s.lower())

class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.tf = [Counter(tok(d)) for d in docs]
        self.len = np.array([sum(t.values()) for t in self.tf])
        self.k1, self.b, n = k1, b, len(docs)
        df = Counter(w for t in self.tf for w in t)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
    def scores(self, q):
        norm = self.k1 * (1 - self.b + self.b * self.len / self.len.mean())
        out = np.zeros(len(self.tf))
        for w in tok(q):
            f = np.array([t[w] for t in self.tf])
            out += self.idf.get(w, 0) * f * (self.k1 + 1) / (f + norm)
        return out

concepts = [{"password", "login", "sign", "access", "account", "enter", "locked"},
            {"payment", "card", "declined", "refunds", "money", "refund"},
            {"shipping", "address", "order", "parcel", "delivery"}]
def embed(s):                                   # stand-in for a real embedding model
    v = np.array([len(c & set(tok(s))) for c in concepts], float) + 1e-3
    return v / np.linalg.norm(v)
D = np.stack([embed(d) for d in docs])

def ranking(scores): return [int(i) for i in np.argsort(-scores, kind="stable") if scores[i] > 0]
def rrf(rankings, k=60):
    s = Counter()
    for r in rankings:
        for pos, i in enumerate(r, 1): s[i] += 1 / (k + pos)
    return [i for i, _ in s.most_common()]

bm = BM25(docs)
for q in ["ERR-4071", "locked out, cannot enter"]:
    lex, den = ranking(bm.scores(q)), ranking(D @ embed(q))
    print(f"\n{q}\n  lexical : {lex[:3]}\n  dense   : {den[:3]}\n  fused   : {docs[rrf([lex, den])[0]]}")
```

The first question is invisible to dense search, the second to BM25. Fusion solves both.

Run it: `python learn.py run 15`. On a laptop CPU it prints (times will differ):

```text
ERR-4071
  lexical : [1]
  dense   : [3, 0, 4]
  fused   : Error ERR-4071 means the payment card was declined

locked out, cannot enter
  lexical : []
  dense   : [0, 4, 3]
  fused   : Reset your password from the login page
```

## In production

You do not need a new database to begin: PostgreSQL with `pgvector` and full-text search happily handles hundreds of thousands of chunks, with filters and permissions in SQL. Add a reranker before changing the embedding model: it is usually the largest gain for the effort.

## Where it breaks

- **Filtering after the search.** You ask for 10 results, 9 are off limits for the user, one remains.
- **English tokenisation on Italian text.** Without a suitable stemmer "rimborso" and "rimborsi" are different words.
- **Badly tuned approximate index.** HNSW can miss results: compare against exact search now and then.

## Exercise: Fuse rankings, then collapse duplicates

BM25 and dense scores live on different scales, so you combine **positions**. Add weights, then keep only the best passages per document: five chunks of the same PDF are not five sources.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 15
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

On the corpus from the previous lesson compare four variants: BM25, dense, hybrid, hybrid with reranker. **Done when** you have recall at 5 and latency for each, plus three questions solved only by the hybrid.

## Check your understanding

**1. Why does fusion use ranks rather than scores?**

- **A.** Because BM25 and cosine live on incomparable scales
- **B.** Because it is more precise
- **C.** Because scores are not available

<details>
<summary>Answer</summary>

**A.** A BM25 of 12.4 and a cosine of 0.71 cannot be added; a rank can.

</details>

**2. Where does a cross-encoder belong?**

- **A.** Over the whole index
- **B.** In place of embeddings
- **C.** On the top 50-100 candidates

<details>
<summary>Answer</summary>

**C.** It reads question and document together: accurate, but too slow for millions of texts.

</details>

## Go deeper

- [Introduction to Information Retrieval (free book)](https://nlp.stanford.edu/IR-book/)
- [ColBERT: Efficient and Effective Passage Search](https://arxiv.org/abs/2004.12832)

---

[← 14. Splitting documents without splitting meaning](../14-chunking/README.md) &nbsp;·&nbsp; [16. RAG with citations and the nerve to say 'I don't know' →](../16-rag-pipeline/README.md)
