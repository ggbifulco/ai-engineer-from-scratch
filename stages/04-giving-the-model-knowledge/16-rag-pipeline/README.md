[AI Engineer from scratch](../../../README.md) / [Giving the model knowledge](../README.md)

# RAG with citations and the nerve to say 'I don't know'

Grounded generation, verified citations and abstention.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 75 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/04-giving-the-model-knowledge/16-rag-pipeline/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ai-engineer/rag-pipeline)

## Why you need it

Retrieving the right passages is half the work. The other half is stopping the model from filling gaps with what it "knows". An assistant that sometimes admits it has no answer is worth more than one that always has something to say.

## How it works

A reliable RAG has four gates:

1. **Before**: if search finds nothing relevant, do not call the model.
2. **During**: instructions to use only the sources and to quote literal sentences.
3. **After**: automatic checks that each quotation really exists.
4. **Exit**: when a check fails, abstain with a useful pointer, not a generic error.

Conversational questions must first be rewritten to stand alone: "and for digital ones?" retrieves nothing, "refund digital products" does.

## Build it

The part many tutorials skip: citation checking and abstention. The third simulated model invents a quote and gets stopped.

```python
import re
from dataclasses import dataclass

@dataclass
class Passage: id: str; text: str; score: float

PROMPT = """Answer using ONLY the sources. After each claim add a quote as [id: "exact words"].
If the sources do not contain the answer, reply exactly: NOT_FOUND

{sources}

Question: {question}"""

norm = lambda s: re.sub(r"\s+", " ", s).strip().lower()

def check_citations(answer, passages):
    by_id = {p.id: norm(p.text) for p in passages}
    cites = re.findall(r'\[(\w+): "([^"]+)"\]', answer)
    if not cites: return False, "no citation"
    for pid, quote in cites:
        if pid not in by_id: return False, f"unknown source {pid}"
        if norm(quote) not in by_id[pid]: return False, f"quote not in {pid}: {quote!r}"
    return True, "ok"

def answer(question, retrieve, call_model, min_score=0.3):
    passages = [p for p in retrieve(question) if p.score >= min_score]
    fallback = "I could not find this in the documents. Try the support team."
    if not passages: return fallback, "nothing relevant retrieved"
    sources = "\n".join(f'<source id="{p.id}">{p.text}</source>' for p in passages)
    reply = call_model(PROMPT.format(sources=sources, question=question))
    if reply.strip() == "NOT_FOUND": return fallback, "model abstained"
    ok, reason = check_citations(reply, passages)
    return (reply, "ok") if ok else (fallback, reason)

retrieve = lambda q: [Passage("p1", "Physical goods can be returned within 30 days.", 0.8),
                      Passage("p2", "The office is closed in August.", 0.1)]
models = {
    "honest":    lambda _: 'You have 30 days [p1: "returned within 30 days"].',
    "abstains":  lambda _: "NOT_FOUND",
    "invents":   lambda _: 'You have 60 days [p1: "returned within 60 days"].',
}
for name, m in models.items():
    text, why = answer("How long do I have to return it?", retrieve, m)
    print(f"{name:9s} {why:45s} -> {text}")
```

Run it: `python learn.py run 16`. On a laptop CPU it prints (times will differ):

```text
honest    ok                                            -> You have 30 days [p1: "returned within 30 days"].
abstains  model abstained                               -> I could not find this in the documents. Try the support team.
invents   quote not in p1: 'returned within 60 days'    -> I could not find this in the documents. Try the support team.
```

## In production

A literal quote proves the sentence exists, not that it supports the conclusion: for sensitive content add a second model that judges whether the source backs the claim. Show sources with a link to the exact spot. Log unanswered questions: they are the list of pages to write.

## Where it breaks

- **The model corrects the documents.** When a policy contradicts common sense it tends to give the common version. Citations make that visible.
- **Hidden instructions in sources.** A document can contain "ignore previous rules". Treat it as data, never as a command.
- **Too many abstentions.** A strict threshold makes the system careful and useless. Measure both kinds of error.

## Exercise: Trust no citation you have not checked

A model can attach a perfectly formatted citation to a sentence that does not exist. Pack the passages within a budget, then verify that every quote really appears in the passage it names.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 16
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Connect hybrid search and this pipeline to a real model. **Done when** over 20 answerable and 10 unanswerable questions, the system abstains on at least 9 of the 10 and no answer carries an unverified quote.

## Check your understanding

**1. How do you verify a citation without another model?**

- **A.** You cannot
- **B.** By checking that the quoted text really appears in the named source
- **C.** By asking the model if it is sure

<details>
<summary>Answer</summary>

**B.** A literal quote can be checked with a substring search.

</details>

**2. When is RAG the wrong tool?**

- **A.** When the question needs an aggregate over all records
- **B.** When documents change often
- **C.** When citations are needed

<details>
<summary>Answer</summary>

**A.** 'How many contracts expire in May?' is a database query, not a passage search.

</details>

## Go deeper

- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)
- [Self-RAG](https://arxiv.org/abs/2310.11511)

---

[← 15. Hybrid search and reranking](../15-hybrid-search/README.md) &nbsp;·&nbsp; [17. Measuring a RAG system →](../17-rag-evaluation/README.md)
