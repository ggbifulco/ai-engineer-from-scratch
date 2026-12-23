[AI Engineer from scratch](../../../README.md) / [Production](../README.md)

# Observing an LLM system in production

Traces, quality signals and alerts: knowing what happened and why.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/06-production/27-llm-observability/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ai-engineer/llm-observability)

## Why you need it

Classic monitoring says whether the service responds. An LLM system can always respond, quickly, and talk nonsense. You need two views together: the engineer's (timings, errors, costs) and the user's (was it right? did it help?).

## How it works

The basic unit is the **trace**: a tree of operations with start, duration and attributes. One question becomes search, rerank, model call, verification. Each node records versions of prompt, model and index, so you can answer "what changed on Tuesday?".

Above traces sit three levels of signals: **operational** (latency, errors, tokens, cost), **behavioural** (abstentions, repairs, steps per task), **quality** (judgements on a sample, user reactions). Behavioural ones are the most underrated: they cost nothing and often move first.

## Build it

A minimal tracer with nested context and masking of personal data, plus an alert that compares today with the norm.

```python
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
```

Run it: `python learn.py run 27`. On a laptop CPU it prints (times will differ):

```text
answer 31.0ms {'question': 'I am <email>, where is my refund?', 'prompt_version': 'v12'}
  retrieve 10.6ms {'index': '2026-05-01', 'hits': 4}
  generate 20.3ms {'model': 'model-x', 'tokens_in': 1800, 'tokens_out': 120, 'stop': 'end'}
abstention rate: today 19%, usual 6% -> ALERT (z=12.9)
repair rate: today 4%, usual 3% -> ok (z=1.7)
```

## In production

Use OpenTelemetry with the generative AI conventions: you can change viewer without rewriting code. Mask personal data **before** storing it, set an expiry and limit who can read traces. Score 1-5% of traffic with a judge, prioritising cases with odd signals. Every alert must say what to do, including how to roll back.

## Where it breaks

- **Counting only thumbs down.** Very few users vote. Watch rephrased questions and handovers to an operator too.
- **The provider updates the model.** With a generic alias, behaviour can change without a release of yours. Pin the version.
- **Traces with no expiry.** They become the company's largest store of personal data.

## Exercise: Where the time goes, without leaking secrets

A trace is useful only if it points at the culprit and is safe to share. Compute the **own** time of every span, find the slowest chain, and redact personal data, checking card numbers with the Luhn formula so order numbers stay readable.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 27
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Instrument your agent or RAG with OpenTelemetry and an open-source viewer. **Done when** someone unfamiliar with the project, starting only from a user report, finds the cause in ten minutes.

## Check your understanding

**1. A user reports a wrong answer from yesterday. What do you need to understand it?**

- **A.** Average latency
- **B.** The request count
- **C.** The trace with context, versions and tool calls

<details>
<summary>Answer</summary>

**C.** Without the exact input the problem cannot be reproduced.

</details>

**2. Latency and errors are normal but quality dropped. Which signal reveals it?**

- **A.** Scoring a sample of traffic
- **B.** CPU usage
- **C.** HTTP codes

<details>
<summary>Answer</summary>

**A.** A wrong answer is a very fast 200 OK.

</details>

## Go deeper

- [OpenTelemetry: Semantic conventions for generative AI](https://opentelemetry.io/docs/specs/semconv/gen-ai/)
- [Google SRE Book: Monitoring Distributed Systems](https://sre.google/sre-book/monitoring-distributed-systems/)

---

[← 26. Serving an open LLM](../26-llm-serving/README.md) &nbsp;·&nbsp; [Back to the course →](../../../README.md)
