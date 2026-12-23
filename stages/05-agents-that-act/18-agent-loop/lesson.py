"""The agent loop

Observe, decide, act, stop: a complete agent in one file.
https://futureintelligence.space/academy/paths/ai-engineer/agent-loop
"""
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
