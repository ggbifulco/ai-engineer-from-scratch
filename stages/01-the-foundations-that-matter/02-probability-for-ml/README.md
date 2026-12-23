[AI Engineer from scratch](../../../README.md) / [The foundations that matter](../README.md)

# Probability for people who train models

Likelihood, entropy and cross-entropy: where the losses you use every day come from.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 75 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/01-the-foundations-that-matter/02-probability-for-ml/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ai-engineer/probability-for-ml)

## Why you need it

A classifier does not answer "cat": it answers "cat, 73%". An LLM does not write words: it produces a distribution over its vocabulary and draws from it. If you do not know where the loss comes from, you treat it as a spell and cannot explain why a model can improve it while getting worse at the job.

## How it works

- **Likelihood.** How probable the observed data is, according to the model. Training means searching for the parameters that make it largest.
- **Logarithm.** Multiplying thousands of probabilities hits numerical zero. The log turns the product into a sum: same solution, manageable numbers.
- **Cross-entropy.** `-log p(right answer)`, averaged. Zero when the model is certain and right, huge when it is certain and wrong.
- **Bayes.** The updated belief is proportional to the initial one times the evidence. This is why a rare event stays unlikely even after a strong signal.
- **Perplexity.** The exponential of cross-entropy: "between how many equally likely options is the model hesitating?".

## Build it

We estimate a biased coin by maximising likelihood, then write a numerically stable cross-entropy.

```python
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
```

Run it: `python learn.py run 2`. On a laptop CPU it prints (times will differ):

```text
best p on the grid: 0.71  observed rate: 0.71
loss per example: [ 0.036  1.099  9.    -0.   ]
perplexity of 'no idea': 3.0
```

## In production

The initial loss is a free test: with *K* balanced classes and a freshly initialised model it should be about `ln K`. Ten classes, 2.30. If it starts at 15 something is wrong before training begins. In frameworks always pass logits to the loss, never probabilities: the stable version is built in.

## Where it breaks

- **Softmax applied twice.** PyTorch's `CrossEntropyLoss` already includes it. Add your own and the model learns slowly and badly, with no error.
- **Mistaking probability for trust.** A 0.9 from a network does not mean it is right 9 times out of 10. Only calibration gives you that.
- **Ignoring the base rate.** A metric that shines on balanced data can collapse when real positives are one in a thousand.

## Exercise: A naive Bayes spam filter

Write a complete text classifier with nothing but counts and logarithms. The two traps are words never seen in training, which would zero the whole product, and long messages, whose probability underflows unless you add logs.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 2
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Write a naive Bayes spam filter on an SMS dataset using only counts and logs. **Done when** it handles unseen words without returning zero and you can list the 10 words that move the decision most.

## Check your understanding

**1. A 99% accurate test flags a disease affecting 1 in 10,000 people. You test positive. How likely are you to be ill?**

- **A.** About 99%
- **B.** About 50%
- **C.** About 1%

<details>
<summary>Answer</summary>

**C.** The 9,999 healthy people yield about 100 false positives against 1 true positive. The base rate dominates.

</details>

**2. Minimising cross-entropy is the same as…**

- **A.** maximising the likelihood of the data
- **B.** minimising accuracy
- **C.** maximising the model's entropy

<details>
<summary>Answer</summary>

**A.** Cross-entropy is the average log-likelihood with its sign flipped.

</details>

## Go deeper

- [Seeing Theory](https://seeing-theory.brown.edu/)
- [Christopher Olah: Visual Information Theory](https://colah.github.io/posts/2015-09-Visual-Information/)

---

[← 1. Thinking in vectors with NumPy](../01-numpy-vectors/README.md) &nbsp;·&nbsp; [3. Gradients and autodiff from scratch →](../03-gradients-autodiff/README.md)
