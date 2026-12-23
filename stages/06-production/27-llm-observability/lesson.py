"""Observing an LLM system in production

Traces, quality signals and alerts: knowing what happened and why.
https://futureintelligence.space/academy/paths/ai-engineer/llm-observability
"""
import contextvars, re, time, uuid
from contextlib import contextmanager
from statistics import mean, stdev

current = contextvars.ContextVar("span", default=None)
SPANS = []

def redact(v):
    if not isinstance(v, str): return v
    v = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "<email>", v)
    return re.sub(r"\b(?:\d[ -]?){13,16}\b", "<card>", v)

@contextmanager
def span(name, **attrs):
    parent = current.get()
    s = dict(id=uuid.uuid4().hex[:8], name=name, parent=parent and parent["id"],
             trace=parent["trace"] if parent else uuid.uuid4().hex[:8], error=None,
             attrs={k: redact(v) for k, v in attrs.items()})
    token, t0 = current.set(s), time.perf_counter()
    try: yield s["attrs"]
    except Exception as e: s["error"] = repr(e); raise
    finally:
        s["ms"] = round((time.perf_counter() - t0) * 1000, 1)
        SPANS.append(s); current.reset(token)

with span("answer", question="I am anna@mail.example, where is my refund?", prompt_version="v12"):
    with span("retrieve", index="2026-05-01") as a:
        time.sleep(0.01); a["hits"] = 4
    with span("generate", model="model-x") as a:
        time.sleep(0.02); a.update(tokens_in=1800, tokens_out=120, stop="end")

def show(parent=None, depth=0):
    for s in [s for s in SPANS if s["parent"] == parent]:
        print("  " * depth + f"{s['name']} {s['ms']}ms {s['attrs']}"); show(s["id"], depth + 1)
show()

def alert(history, today, name, z=3):
    m, sd = mean(history), stdev(history)
    score = (today - m) / sd if sd else 0
    print(f"{name}: today {today:.0%}, usual {m:.0%} -> {'ALERT' if abs(score) > z else 'ok'} (z={score:.1f})")
alert([.06, .07, .05, .06, .08, .06, .07], .19, "abstention rate")
alert([.02, .03, .02, .04, .03, .02, .03], .04, "repair rate")
