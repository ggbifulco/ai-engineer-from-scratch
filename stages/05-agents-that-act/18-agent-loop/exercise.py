"""A loop that knows when to stop

Instructions in README.md. Check your work with: python learn.py check 18
"""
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
    raise NotImplementedError("your turn")
