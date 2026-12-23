[AI Engineer from scratch](../../../README.md) / [Steering the model](../README.md)

# Cost and latency: do the maths first

Tokens, caching, routing and batching: spend less without losing quality.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 55 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/03-steering-the-model/13-llm-cost-latency/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ai-engineer/llm-cost-latency)

## Why you need it

A prototype at 5 euros a day becomes a budget line when users arrive. Cost is not a problem for later: it comes from architectural choices that will be hard to change. The good news is that the arithmetic is very simple.

## How it works

Cost is `tokens_in × price_in + tokens_out × price_out`, with output tokens typically much dearer. Latency has two parts: **time to first token**, tied to input, and **time per token**, tied to output.

The levers, simplest first:

1. **Remove** useless context and shorten answers.
2. **Prefix caching** for repeated instructions and documents.
3. **Routing**: small model by default, large only when needed.
4. **Async batches**, often discounted, for anything that can wait.
5. **Streaming**: it does not cut cost, but it does cut perceived waiting.

## Build it

A simulator to compare strategies before writing code. Prices are made up: replace them with your provider's price list.

```python
from dataclasses import dataclass

@dataclass
class Model:
    price_in: float; price_out: float     # per million tokens, illustrative numbers
    success: float                        # share of tasks solved, from YOUR evaluation

SMALL, LARGE = Model(0.5, 2.5, 0.80), Model(5.0, 25.0, 0.96)
CACHED = 0.1                              # cached input billed at 10%, check your provider

def call_cost(m, fixed, variable, out, cache=False):
    fixed_price = m.price_in * (CACHED if cache else 1)
    return (fixed * fixed_price + variable * m.price_in + out * m.price_out) / 1e6

def report(name, cost, success):
    print(f"{name:30s} {cost * 1000:7.2f} per 1k tasks   success {success:.1%}   "
          f"per 1k successes {cost / success * 1000:7.2f}")

task = dict(fixed=6000, variable=500, out=400)
report("large", call_cost(LARGE, **task), LARGE.success)
report("large + cache", call_cost(LARGE, **task, cache=True), LARGE.success)
report("small + cache", call_cost(SMALL, **task, cache=True), SMALL.success)

# Cascade: try small, a checker escalates failures. The checker is not perfect.
caught, false_alarm = 0.9, 0.05
s = SMALL.success
escalate = (1 - s) * caught + s * false_alarm
cost = call_cost(SMALL, **task, cache=True) + escalate * call_cost(LARGE, **task, cache=True)
success = s * (1 - false_alarm) + escalate * LARGE.success
report("cascade small -> large", cost, success)
```

On paper the cascade matches the large model at a third of the cost. That rests on two assumptions: that the checker catches mistakes, and that the large model succeeds exactly where the small one fails, whereas hard cases are often hard for both. Lower `caught` to 0.5: quality drops while cost looks even better.

Run it: `python learn.py run 13`. On a laptop CPU it prints (times will differ):

```text
large                            42.50 per 1k tasks   success 96.0%   per 1k successes   44.27
large + cache                    15.50 per 1k tasks   success 96.0%   per 1k successes   16.15
small + cache                     1.55 per 1k tasks   success 80.0%   per 1k successes    1.94
cascade small -> large            4.96 per 1k tasks   success 97.1%   per 1k successes    5.11
```

## In production

Set spending limits per user and per feature, not just globally. Tag each call with the feature that made it, or the bill is a number without an explanation. Watch 95th percentile latency, not the mean: that is where the users who leave are.

## Where it breaks

- **Stacked retries.** Three layers of code retrying three times each make 27 calls for one failure.
- **Loose semantic cache.** Returning one user's answer to another because the question "looks similar" is a privacy incident.
- **Optimising price without measuring quality.** The savings come back as support work.

## Exercise: The price of a correct answer

Price per token is the wrong unit. A cheap model that fails half the time makes you pay for retries and for the people who fix what slips through. Compute the cost of a **resolved** case, then find when a cascade pays off.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 13
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Feed the simulator with a real case: measured tokens, real prices, success rate from your evaluation. **Done when** you propose a strategy with an estimated monthly cost and name the threshold that would change your mind.

## Check your understanding

**1. The most useful cost metric for a product is…**

- **A.** price per million tokens
- **B.** cost per successful task
- **C.** number of calls

<details>
<summary>Answer</summary>

**B.** A cheap model needing three attempts can cost more than a pricey one that succeeds first time.

</details>

**2. What cuts time to first token most with a long, fixed prompt?**

- **A.** Prefix caching
- **B.** A shorter answer
- **C.** A lower temperature

<details>
<summary>Answer</summary>

**A.** Time to first token depends mostly on processing the input.

</details>

## Go deeper

- [FrugalGPT](https://arxiv.org/abs/2305.05176)
- [RouteLLM: Learning to Route LLMs with Preference Data](https://arxiv.org/abs/2406.18665)

---

[← 12. Engineering the context](../12-context-engineering/README.md) &nbsp;·&nbsp; [14. Splitting documents without splitting meaning →](../../04-giving-the-model-knowledge/14-chunking/README.md)
