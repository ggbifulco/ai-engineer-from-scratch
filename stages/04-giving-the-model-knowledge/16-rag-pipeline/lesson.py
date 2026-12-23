"""RAG with citations and the nerve to say 'I don't know'

Grounded generation, verified citations and abstention.
https://futureintelligence.space/academy/paths/ai-engineer/rag-pipeline
"""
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
