[AI Engineer from scratch](../../../README.md) / [Agents that act](../README.md)

# The agent loop

Observe, decide, act, stop: a complete agent in one file.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 75 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/05-agents-that-act/18-agent-loop/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ai-engineer/agent-loop)

## Why you need it

Under every agent framework there is a `while` loop of a few lines. Seeing it bare helps you decide when you need an agent and when a function will do, and shows where costs, hangs and odd behaviour creep in.

## How it works

On each turn the model receives the history and the list of tools. It can answer, and the loop ends, or ask to use a tool. Your code runs it and appends the result to the history. The model **executes nothing**: it proposes, you dispose.

Three limits make the loop safe: maximum steps, spending budget, repetition detection. Every exit must have a recorded reason.

## Build it

The complete loop. The model is a script that includes a mistake to recover from and, in the second case, a stall.

```python
import json
from dataclasses import dataclass, field

TOOLS = {}
def tool(fn): TOOLS[fn.__name__] = fn; return fn

@tool
def get_order(order_id: str):
    orders = {"8812": {"status": "delivered", "days_ago": 12}}
    if order_id not in orders:
        raise ValueError(f"no order {order_id!r}. Ids are 4 digits, e.g. '8812'")
    return orders[order_id]

@dataclass
class Run:
    answer: str | None = None
    stopped: str = ""
    trace: list = field(default_factory=list)

def run_agent(question, call_model, max_steps=8):
    messages, seen, run = [{"role": "user", "content": question}], {}, Run()
    for step in range(max_steps):
        move = call_model(messages, list(TOOLS))          # {"answer": ...} or {"tool":, "args":}
        if "answer" in move:
            run.answer, run.stopped = move["answer"], "done"
            return run
        key = json.dumps(move, sort_keys=True)
        seen[key] = seen.get(key, 0) + 1
        if seen[key] >= 3:                                # same call, same args, third time
            run.stopped = "loop detected"; return run
        try:
            if move["tool"] not in TOOLS: raise ValueError(f"unknown tool, available: {list(TOOLS)}")
            result = json.dumps(TOOLS[move["tool"]](**move["args"]))
        except Exception as e:                            # errors are observations, not crashes
            result = f"ERROR: {e}"
        run.trace.append((move["tool"], move["args"], result))
        messages += [{"role": "assistant", "content": key}, {"role": "tool", "content": result}]
    run.stopped = "step limit"
    return run

script = iter([{"tool": "get_order", "args": {"order_id": "#8812"}},
               {"tool": "get_order", "args": {"order_id": "8812"}},
               {"answer": "Delivered 12 days ago, so it is within the 30-day window."}])
good = run_agent("Can I return order #8812?", lambda m, t: next(script))
for t in good.trace: print("  ", t)
print(good.stopped, "->", good.answer)

stuck = run_agent("...", lambda m, t: {"tool": "get_order", "args": {"order_id": "0"}})
print(stuck.stopped, "after", len(stuck.trace), "calls")
```

Run it: `python learn.py run 18`. On a laptop CPU it prints (times will differ):

```text
   ('get_order', {'order_id': '#8812'}, "ERROR: no order '#8812'. Ids are 4 digits, e.g. '8812'")
   ('get_order', {'order_id': '8812'}, '{"status": "delivered", "days_ago": 12}')
done -> Delivered 12 days ago, so it is within the 30-day window.
loop detected after 2 calls
```

## In production

Use your provider's native tool calling, which validates arguments and supports parallel calls. Save state after every step so a restart does not begin again. For irreversible actions (payments, sends, deletions) separate **propose** from **confirm** and put a person in between.

## Where it breaks

- **Claimed but not done.** "I sent the email" with no call in the log. Verify the effect, not the sentence.
- **Compounding errors.** Ten steps at 95% reliability give a task that succeeds 60% of the time. Fewer steps, more checks.
- **Actions repeated after a restart.** Without idempotency keys the customer is refunded twice.

## Exercise: A loop that knows when to stop

Write the core of an agent. It must survive tools that fail or do not exist, notice when the model repeats the same call, and always say **why** it stopped.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 18
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Connect the loop to a real model with three tools, one of which fails randomly one time in four. **Done when** it completes 18 tasks out of 20 and each failure has a readable stop reason.

## Check your understanding

**1. The task always has the same three steps. Do you need an agent?**

- **A.** Yes, always
- **B.** Only with a large model
- **C.** No: a fixed sequence is cheaper and more predictable

<details>
<summary>Answer</summary>

**C.** An agent earns its place when the path is not known in advance.

</details>

**2. A tool raises an exception. What should the loop do?**

- **A.** Return the error to the model as an observation
- **B.** Kill the program
- **C.** Retry silently for ever

<details>
<summary>Answer</summary>

**A.** A clear error message is information: the model can fix its arguments.

</details>

## Go deeper

- [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)
- [Anthropic: Building effective agents](https://www.anthropic.com/engineering/building-effective-agents)

---

[← 17. Measuring a RAG system](../../04-giving-the-model-knowledge/17-rag-evaluation/README.md) &nbsp;·&nbsp; [19. Designing tools for a model →](../19-tool-design/README.md)
