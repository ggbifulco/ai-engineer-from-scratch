"""Probability for people who train models

Likelihood, entropy and cross-entropy: where the losses you use every day come from.
https://futureintelligence.space/academy/paths/ai-engineer/probability-for-ml
"""
import numpy as np
rng = np.random.default_rng(2)

flips = rng.random(200) < 0.7                 # a coin that lands heads 70% of the time
grid = np.linspace(0.01, 0.99, 99)
loglik = flips.sum() * np.log(grid) + (~flips).sum() * np.log(1 - grid)
print("best p on the grid:", grid[loglik.argmax()].round(2), " observed rate:", flips.mean())

def cross_entropy(logits, target):
    # subtract the max first: exp() of a large number overflows
    z = logits - logits.max(axis=-1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
    return -logp[np.arange(len(target)), target]

logits = np.array([[4.0, 0.0, 0.0],     # confident and right
                   [0.0, 0.0, 0.0],     # no idea
                   [0.0, 9.0, 0.0],     # confident and wrong
                   [1000.0, 0.0, 0.0]]) # would overflow without the shift
loss = cross_entropy(logits, np.array([0, 0, 0, 0]))
print("loss per example:", loss.round(3))
print("perplexity of 'no idea':", np.exp(loss[1]).round(2))   # 3 classes -> 3
