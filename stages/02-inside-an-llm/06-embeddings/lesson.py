"""Embeddings: meaning as position

From context to vectors, from similarity to semantic search.
https://futureintelligence.space/academy/paths/ai-engineer/embeddings
"""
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
