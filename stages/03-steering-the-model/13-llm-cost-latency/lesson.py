"""Cost and latency: do the maths first

Tokens, caching, routing and batching: spend less without losing quality.
https://futureintelligence.space/academy/paths/ai-engineer/llm-cost-latency
"""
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
