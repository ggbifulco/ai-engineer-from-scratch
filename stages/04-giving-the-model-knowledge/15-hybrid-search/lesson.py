"""Hybrid search and reranking

BM25 plus vectors plus a final re-ordering: each covers the other's blind spots.
https://futureintelligence.space/academy/paths/ai-engineer/hybrid-search
"""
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
