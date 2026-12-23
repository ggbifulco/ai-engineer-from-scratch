"""A loop that knows when to stop: reference solution"""
import json


def run_agent(call_model, tools, question, max_steps=8, max_repeats=2):
    """call_model(messages) returns {"answer": str} or {"tool": name, "args": dict}.

    Start from [{"role": "user", "content": question}]. For each tool call append the model's decision as
    {"role": "assistant", "content": <json of the decision>} and the outcome as {"role": "tool", "content": str}.
    An unknown tool or an exception becomes a tool message starting with "ERROR: ".

    Return {"answer", "stop", "steps"}: steps counts the model calls, stop is
    - "answered"
    - "repeated_call" as soon as an identical call (same tool, same args) is requested more than max_repeats
      times (the extra one is not executed)
    - "max_steps"
    answer is None unless answered.
    """
    messages = [{"role": "user", "content": question}]
    seen = {}
    for step in range(1, max_steps + 1):
        decision = call_model(messages)
        if "answer" in decision:
            return {"answer": decision["answer"], "stop": "answered", "steps": step}
        key = json.dumps([decision["tool"], decision["args"]], sort_keys=True)
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > max_repeats:
            return {"answer": None, "stop": "repeated_call", "steps": step}
        try:
            if decision["tool"] not in tools:
                raise LookupError(f"unknown tool {decision['tool']}, available: {sorted(tools)}")
            outcome = str(tools[decision["tool"]](**decision["args"]))
        except Exception as error:
            outcome = f"ERROR: {error}"
        messages.append({"role": "assistant", "content": json.dumps(decision)})
        messages.append({"role": "tool", "content": outcome})
    return {"answer": None, "stop": "max_steps", "steps": max_steps}
