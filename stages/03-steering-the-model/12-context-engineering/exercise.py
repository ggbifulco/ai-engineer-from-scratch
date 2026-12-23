"""Compact a conversation

Instructions in README.md. Check your work with: python learn.py check 12
"""
def size(messages):
    """Rough token count: one per word."""
    return sum(len(m["content"].split()) for m in messages)


def compact(messages, budget, summarise, keep_last=4):
    """Return messages unchanged if they fit the budget. Otherwise:

    system messages + one summary + the last `keep_last` messages.

    - the summary is {"role": "user", "content": "Summary so far: " + summarise(dropped messages)}
    - if the kept tail starts with a "tool" message, extend it backwards to include the
      message that made the call
    - if nothing would be dropped, return messages unchanged
    """
    raise NotImplementedError("your turn")
