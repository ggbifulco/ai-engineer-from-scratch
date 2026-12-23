[AI Engineer from scratch](../../../README.md) / [Steering the model](../README.md)

# Engineering the context

A finite token budget: what goes in, in which order, and what stays out.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/03-steering-the-model/12-context-engineering/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ai-engineer/context-engineering)

## Why you need it

The model knows only two things: what it learnt in training and what you put in front of it now. When an application gets it wrong, very often the right information was not in the context, or it was there but buried under thirty irrelevant pages.

## How it works

Treat context as a budget split between competing items: instructions, tools, retrieved documents, history, question, room for the answer. Four moves to manage it:

- **Select**: only what this request needs.
- **Order**: stable parts first for the cache, the question last, close to the answer.
- **Compress**: summarise old history while keeping decisions, constraints and numbers.
- **Offload**: store bulky results in files and leave only a reference in context.

## Build it

A context assembler with priorities and a budget. Mandatory parts always go in, the rest while there is room, and every exclusion is recorded.

```python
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
```

Run it: `python learn.py run 12`. On a laptop CPU it prints (times will differ):

```text
dropped: ['doc_3'] | tokens left: 97
order  : ['instructions', 'doc_1', 'doc_2', 'history_summary', 'question']
```

## In production

Log the exact context sent at every call, not just the reply: it is the first place to look when something goes wrong. For long conversations summarise at a threshold, say 70% of the budget, and keep the latest exchanges verbatim. Test the summary with questions on specific facts: numeric details vanish first.

## Where it breaks

- **Contradicting sources.** Two versions of one policy in context and the model picks at random. Add dates and precedence.
- **Leftovers from failed attempts.** An error left in the history influences every later reply.
- **Too many tools.** Each definition takes tokens and raises the odds of choosing the wrong one.

## Exercise: Compact a conversation

Long conversations do not fit forever. Compress the middle while keeping what matters: the system message, the latest turns, and tool results together with the call that produced them, because most APIs reject an orphan result.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 12
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

On an LLM application, yours or a sample, remove one context part at a time and re-measure quality over 20 cases. **Done when** you have a table of "part, tokens, effect on score" and have deleted at least one useless part.

## Check your understanding

**1. The window holds a million tokens. Should you fill it?**

- **A.** No: cost and latency grow and attention spreads thin
- **B.** Yes, more context is always better
- **C.** Yes, but only with English text

<details>
<summary>Answer</summary>

**A.** The technical limit is not the best operating point.

</details>

**2. Why put the parts that never change first?**

- **A.** The model only reads the beginning
- **B.** For readability
- **C.** To benefit from prefix caching

<details>
<summary>Answer</summary>

**C.** Caching reuses only an identical prefix: a timestamp at the top invalidates it on every request.

</details>

## Go deeper

- [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172)
- [Anthropic: Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)

---

[← 11. Structured outputs that do not break](../11-structured-outputs/README.md) &nbsp;·&nbsp; [13. Cost and latency: do the maths first →](../13-llm-cost-latency/README.md)
