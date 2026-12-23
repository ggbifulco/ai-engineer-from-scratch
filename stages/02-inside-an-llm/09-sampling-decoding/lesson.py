"""From distribution to sentence

Temperature, top-p and min-p: the knobs between monotonous and unhinged.
https://futureintelligence.space/academy/paths/ai-engineer/sampling-decoding
"""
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
