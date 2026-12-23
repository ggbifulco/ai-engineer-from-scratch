"""Compact a conversation: reference solution"""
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
    if size(messages) <= budget:
        return messages
    system = [m for m in messages if m["role"] == "system"]
    rest = [m for m in messages if m["role"] != "system"]
    cut = max(0, len(rest) - keep_last)
    while cut > 0 and rest[cut]["role"] == "tool":
        cut -= 1
    if cut == 0:
        return messages
    summary = {"role": "user", "content": "Summary so far: " + summarise(rest[:cut])}
    return system + [summary] + rest[cut:]
