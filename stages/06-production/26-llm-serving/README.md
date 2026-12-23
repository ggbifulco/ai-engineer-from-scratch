[AI Engineer from scratch](../../../README.md) / [Production](../README.md)

# Serving an open LLM

Continuous batching, KV cache and sizing: how many users one GPU can hold.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 75 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/06-production/26-llm-serving/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ai-engineer/llm-serving)

## Why you need it

Hosting your own model makes sense for confidentiality, high steady volume, or an adapted model. It does not make sense to save money on light traffic: a running GPU costs at night too. Before deciding you need two sums: how much memory and how many tokens per second.

## How it works

Generation has two phases. **Prefill** reads the whole prompt at once and is limited by compute. **Decode** produces one token at a time and is limited by memory bandwidth. Hence two metrics: time to first token and time between tokens.

Memory is split between weights and KV cache. For each token the cache takes `2 × layers × kv_heads × head_size × bytes`. Modern servers manage it in pages, reuse common prefixes and do **continuous batching**: at each step finished requests leave and others join.

## Build it

First the memory sum, then a simulation comparing static and continuous batching.

```python
import random
from collections import deque
random.seed(0)

def capacity(gpu_gb, params_b, bits, layers, kv_heads, head_dim, tokens_per_request, kv_bytes=2, usable=0.9):
    weights = params_b * bits / 8                                    # GB
    kv_token = 2 * layers * kv_heads * head_dim * kv_bytes           # bytes per token
    free = gpu_gb * usable - weights
    return weights, kv_token * tokens_per_request / 1e9, int(free * 1e9 / (kv_token * tokens_per_request))

# an illustrative 8B-class model: 32 layers, 8 KV heads of size 128
for bits in (16, 4):
    w, per_req, n = capacity(24, 8, bits, 32, 8, 128, tokens_per_request=4000)
    print(f"{bits:2d}-bit weights {w:4.1f} GB, KV per request {per_req:.2f} GB -> about {n} concurrent requests")

lengths = [random.choice([20, 40, 60, 400]) for _ in range(200)]     # tokens each answer needs

def static(lengths, slots):
    steps = sum(max(lengths[i:i + slots]) for i in range(0, len(lengths), slots))
    return steps, sum(lengths) / (steps * slots)

def continuous(lengths, slots):
    queue, active, steps = deque(lengths), [], 0
    while queue or active:
        while queue and len(active) < slots: active.append(queue.popleft())
        active = [n - 1 for n in active if n > 1]                    # one token each, finished ones leave
        steps += 1
    return steps, sum(lengths) / (steps * slots)

for name, f in {"static": static, "continuous": continuous}.items():
    steps, use = f(lengths, slots=16)
    print(f"{name:10s} {steps:5d} steps, slots busy {use:.0%}")
```

Run it: `python learn.py run 26`. On a laptop CPU it prints (times will differ):

```text
16-bit weights 16.0 GB, KV per request 0.52 GB -> about 10 concurrent requests
 4-bit weights  4.0 GB, KV per request 0.52 GB -> about 33 concurrent requests
static      5200 steps, slots busy 30%
continuous  1720 steps, slots busy 90%
```

## In production

The usual route is vLLM or an equivalent server, which exposes an OpenAI-compatible API and Prometheus metrics on `/metrics`:

```bash
vllm serve <model-id> --max-model-len 8192
```

Load test with **realistic** lengths and raise the request rate until time to first token breaks your target: that is the practical limit. Cap maximum length, use a queue that rejects explicitly and keep a fallback provider. Check the model licence before you ship.

## Where it breaks

- **Testing with ten-word prompts.** In production they are three thousand and capacity collapses.
- **Autoscaling on GPU utilisation.** It looks full even when it is not. Use queue length and latency.
- **Cold start.** Loading tens of gigabytes takes minutes: keep at least one warm replica.

## Exercise: Prefix caching

A thousand requests that share the same system prompt should not compute it a thousand times. Implement the block-based prefix cache used by inference servers: a block is reusable only if everything **before** it is identical too.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 26
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Serve a small open model, even on a GPU rented for an hour, and load test it. **Done when** you have a chart of latency against requests per second and a cost per million tokens compared with an API.

## Check your understanding

**1. What usually limits the number of concurrent requests?**

- **A.** Memory for the KV cache
- **B.** The vocabulary size
- **C.** The temperature

<details>
<summary>Answer</summary>

**A.** Each active request takes space proportional to its tokens.

</details>

**2. Main benefit of continuous batching?**

- **A.** More accurate answers
- **B.** A free slot is refilled at once, without waiting for the whole batch
- **C.** Less memory per request

<details>
<summary>Answer</summary>

**B.** Answers vary a lot in length: waiting for the longest leaves the GPU idle.

</details>

## Go deeper

- [vLLM documentation](https://docs.vllm.ai/en/latest/)
- [Efficient Memory Management for LLM Serving with PagedAttention](https://arxiv.org/abs/2309.06180)

---

[← 25. Quantization: the same weights in fewer bits](../25-quantization/README.md) &nbsp;·&nbsp; [27. Observing an LLM system in production →](../27-llm-observability/README.md)
