[AI Engineer from scratch](../../../README.md) / [Production](../README.md)

# Evaluating LLM applications

Code checks, calibrated judges and comparisons that hold up.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 75 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/06-production/23-llm-evals/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ai-engineer/llm-evals)

## Why you need it

With ordinary software a test says yes or no. With an LLM the same question has a thousand acceptable answers and input is unlimited. Teams without evaluations end up reading ten replies before each release and hoping.

## How it works

Start from failures, not metrics. Read 50 real replies, note what is wrong in your own words, group them. The most frequent groups become your criteria. Then pick the simplest instrument that measures them:

1. **Code**: format, length, presence of a source, numbers that add up.
2. **LLM judge**: one criterion at a time, yes/no with a reason. Scales from 1 to 10 produce noise.
3. **People**: to calibrate the judge and for doubtful cases.

Calibrating means comparing the judge with human labels. Raw agreement misleads when almost everything is "ok": **Cohen's kappa** removes agreement due to chance.

## Build it

Two judges with the same raw agreement but opposite value, and a paired comparison between two versions.

```python
from math import comb

def agreement(human, judge): return sum(h == j for h, j in zip(human, judge)) / len(human)
def kappa(human, judge):
    po, n = agreement(human, judge), len(human)
    pe = sum((human.count(c) / n) * (judge.count(c) / n) for c in {0, 1})
    return (po - pe) / (1 - pe) if pe < 1 else 0.0

human = [1] * 90 + [0] * 10                      # 10 bad answers out of 100
lazy  = [1] * 100                                # approves everything
sharp = [1] * 83 + [0] * 7 + [0] * 7 + [1] * 3   # some false alarms, catches 7 of 10
for name, j in {"lazy": lazy, "sharp": sharp}.items():
    caught = sum(h == 0 and x == 0 for h, x in zip(human, j)) / 10
    print(f"{name:5s} agreement {agreement(human, j):.0%}  kappa {kappa(human, j):.2f}  bad answers caught {caught:.0%}")

def sign_test(old, new):
    """Paired comparison on the same cases: only the cases that changed carry information."""
    wins = sum(n > o for o, n in zip(old, new)); losses = sum(n < o for o, n in zip(old, new))
    n = wins + losses
    p = min(1, 2 * sum(comb(n, k) for k in range(max(wins, losses), n + 1)) / 2 ** n) if n else 1
    return wins, losses, p

old = [1] * 70 + [0] * 30
print("small gain ", sign_test(old, [1] * 67 + [0] * 3 + [1] * 7 + [0] * 23))
print("solid gain ", sign_test(old, [1] * 68 + [0] * 2 + [1] * 14 + [0] * 16))
```

The lazy judge agrees 90% of the time and is worthless. In the comparison, 7 improvements against 3 regressions is not enough to rule out chance; 14 against 2 is.

Run it: `python learn.py run 23`. On a laptop CPU it prints (times will differ):

```text
lazy  agreement 90%  kappa 0.00  bad answers caught 0%
sharp agreement 90%  kappa 0.53  bad answers caught 70%
small gain  (7, 3, 0.34375)
solid gain  (14, 2, 0.004180908203125)
```

## In production

Keep three sets: a small fast one that gates changes in CI, a broad one before releases, one fed by real traffic. For agents score the **final outcome** (was the order really cancelled?) and, separately, the path. Public leaderboards help you choose which models to try, not which one to use.

## Where it breaks

- **Scores that are too high.** A set passing at 100% teaches nothing more. Add hard cases.
- **The judge rewards length.** Verbose answers look better. Check the correlation.
- **A judging prompt that changes with the product.** Today's and yesterday's numbers stop being comparable.

## Exercise: A judge without a favourite side

LLM judges tend to prefer the answer shown first. Ask twice with the order swapped and count a win only when both verdicts agree. Then report the win rate with an interval, because 12 out of 20 proves very little.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 23
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Build the evaluation for a real LLM feature: 50 cases, two code checks, one judge. **Done when** the judge reaches a kappa of at least 0.6 against your labels and the suite runs in CI.

## Check your understanding

**1. When should you use an LLM as a judge?**

- **A.** Always
- **B.** For anything numeric
- **C.** When code cannot express the criterion, and after calibrating it

<details>
<summary>Answer</summary>

**C.** Code is free and deterministic. A judge must first be compared with human labels.

</details>

**2. In an A versus B comparison the judge often prefers the first answer. What do you do?**

- **A.** Score twice with the order swapped
- **B.** Always put the new version first
- **C.** Raise the temperature

<details>
<summary>Answer</summary>

**A.** Count only the wins that survive the swap.

</details>

## Go deeper

- [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685)
- [Hamel Husain: Your AI Product Needs Evals](https://hamel.dev/blog/posts/evals/)

---

[← 22. Prompt injection: defence by design](../../05-agents-that-act/22-prompt-injection/README.md) &nbsp;·&nbsp; [24. Fine-tuning with LoRA →](../24-lora-finetuning/README.md)
