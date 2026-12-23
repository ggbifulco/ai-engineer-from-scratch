"""Engineering the context

A finite token budget: what goes in, in which order, and what stays out.
https://futureintelligence.space/academy/paths/ai-engineer/context-engineering
"""
from dataclasses import dataclass

@dataclass
class Part:
    name: str
    text: str
    priority: int          # 0 = mandatory, higher = first to be dropped
    position: int          # where it goes in the prompt, stable parts first

def tokens(text): return max(1, len(text) // 4)     # rough; use the real tokenizer in production

def assemble(parts, window, reserve_for_answer):
    budget = window - reserve_for_answer
    kept, dropped = [], []
    for p in sorted(parts, key=lambda p: p.priority):
        cost = tokens(p.text)
        if cost <= budget: kept.append(p); budget -= cost
        elif p.priority == 0: raise ValueError(f"mandatory part {p.name!r} does not fit")
        else: dropped.append(p.name)
    prompt = "\n\n".join(f"<{p.name}>\n{p.text}\n</{p.name}>" for p in sorted(kept, key=lambda p: p.position))
    return prompt, dropped, budget

parts = [
    Part("instructions", "Answer from the documents. Say so when they are not enough. " * 4, 0, 0),
    Part("doc_1", "Refunds are accepted within 30 days. " * 20, 1, 1),
    Part("doc_2", "Shipping takes 3 to 5 days. " * 20, 2, 2),
    Part("doc_3", "The company was founded in 1998. " * 60, 5, 3),
    Part("history_summary", "Customer bought on 3 May, order 8812, wants a refund.", 1, 4),
    Part("question", "Can I still return it?", 0, 9),
]
prompt, dropped, left = assemble(parts, window=800, reserve_for_answer=300)
print("dropped:", dropped, "| tokens left:", left)
print("order  :", [line.strip("<>") for line in prompt.splitlines() if line.startswith("<") and "/" not in line])
