"""Serving an open LLM

Continuous batching, KV cache and sizing: how many users one GPU can hold.
https://futureintelligence.space/academy/paths/ai-engineer/llm-serving
"""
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
