"""Measuring a RAG system

Recall, MRR and faithfulness: telling search failures from generation failures.
https://futureintelligence.space/academy/paths/ai-engineer/rag-evaluation
"""
import random
from collections import Counter
random.seed(0)

# gold: id of the right passage (None = unanswerable). ranked: what the search returned.
runs = [
  dict(gold="a", ranked=["a", "x", "y"], abstained=False, correct=True),
  dict(gold="b", ranked=["x", "b", "y"], abstained=False, correct=False),
  dict(gold="c", ranked=["x", "y", "z"], abstained=False, correct=False),
  dict(gold="d", ranked=["d", "x", "y"], abstained=True,  correct=False),
  dict(gold=None, ranked=["x", "y", "z"], abstained=True, correct=True),
  dict(gold=None, ranked=["x", "y", "z"], abstained=False, correct=False),
] * 8

def recall_at(r, k): return float(r["gold"] in r["ranked"][:k])
def rr(r): return 1 / (r["ranked"].index(r["gold"]) + 1) if r["gold"] in r["ranked"] else 0.0

def diagnose(r):
    if r["correct"]: return "ok"
    if r["gold"] is None: return "invented an answer"
    if not recall_at(r, 3): return "not retrieved"
    return "needless abstention" if r["abstained"] else "retrieved but misused"

def bootstrap(values, n=2000):
    means = sorted(sum(random.choices(values, k=len(values))) / len(values) for _ in range(n))
    return means[int(n * .025)], means[int(n * .975)]

answerable = [r for r in runs if r["gold"]]
print("recall@1", sum(recall_at(r, 1) for r in answerable) / len(answerable))
print("recall@3", sum(recall_at(r, 3) for r in answerable) / len(answerable))
print("MRR     ", sum(map(rr, answerable)) / len(answerable))
ok = [float(r["correct"]) for r in runs]
lo, hi = bootstrap(ok)
print(f"correct  {sum(ok) / len(ok):.0%}  (95% interval {lo:.0%} to {hi:.0%}, n={len(ok)})")
print(Counter(map(diagnose, runs)).most_common())
