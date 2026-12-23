[AI Engineer from scratch](../../../README.it.md) / [Dare conoscenza al modello](../README.it.md)

# RAG con citazioni e il coraggio di dire 'non lo so'

Generazione ancorata alle fonti, citazioni verificate e astensione.

[English](README.md) · Italiano &nbsp;|&nbsp; 75 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/04-giving-the-model-knowledge/16-rag-pipeline/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/rag-pipeline)

## Perché ti serve

Recuperare i passaggi giusti è metà del lavoro. L'altra metà è impedire al modello di riempire i buchi con ciò che "sa". Un assistente che ogni tanto ammette di non avere la risposta vale più di uno che ha sempre qualcosa da dire.

## Come funziona

Un RAG affidabile ha quattro cancelli:

1. **Prima**: se la ricerca non trova nulla di pertinente, non chiamare il modello.
2. **Durante**: istruzioni che impongono di usare solo le fonti e di citare frasi letterali.
3. **Dopo**: verifica automatica che ogni citazione esista davvero.
4. **Uscita**: se la verifica fallisce, astensione con un rimando utile, non un errore generico.

Le domande di conversazione vanno prima riscritte in forma autonoma: "e per i digitali?" non recupera nulla, "rimborso prodotti digitali" sì.

## Costruiscilo

La parte che molti tutorial saltano: verifica delle citazioni e astensione. Il terzo modello simulato inventa una fonte e viene fermato.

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

Eseguilo: `python learn.py run 16`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
honest    ok                                            -> You have 30 days [p1: "returned within 30 days"].
abstains  model abstained                               -> I could not find this in the documents. Try the support team.
invents   quote not in p1: 'returned within 60 days'    -> I could not find this in the documents. Try the support team.
```

## In produzione

Una citazione letterale prova che la frase esiste, non che sostenga la conclusione: su contenuti delicati aggiungi un secondo modello che giudica la coerenza tra affermazione e fonte. Mostra le fonti all'utente con un link al punto esatto. Registra le domande senza risposta: sono la lista delle pagine da scrivere.

## Dove si rompe

- **Il modello corregge i documenti.** Se una policy contraddice il senso comune, tende a dare la versione comune. Le citazioni lo rendono visibile.
- **Istruzioni nascoste nelle fonti.** Un documento può contenere "ignora le regole precedenti". Trattalo come dato, mai come comando.
- **Troppe astensioni.** Una soglia severa rende il sistema prudente e inutile. Misura entrambi gli errori.

## Esercizio: Nessuna citazione senza verifica

Un modello può allegare una citazione formattata perfettamente a una frase che non esiste. Componi i passaggi entro un budget, poi verifica che ogni citazione compaia davvero nel passaggio indicato.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 16
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Collega ricerca ibrida e questa pipeline a un modello vero. **È fatto quando** su 20 domande con risposta e 10 senza, il sistema si astiene in almeno 9 delle 10 e nessuna risposta contiene una citazione non verificata.

## Controlla di aver capito

**1. Come verifichi una citazione senza un altro modello?**

- **A.** Non si può
- **B.** Controllando che il testo citato compaia davvero nella fonte indicata
- **C.** Chiedendo al modello se è sicuro

<details>
<summary>Risposta</summary>

**B.** Una citazione letterale si controlla con una ricerca di sottostringa.

</details>

**2. Quando il RAG non è lo strumento giusto?**

- **A.** Quando la domanda richiede di aggregare tutti i record
- **B.** Quando i documenti cambiano spesso
- **C.** Quando servono citazioni

<details>
<summary>Risposta</summary>

**A.** 'Quanti contratti scadono a maggio?' è una query su un database, non una ricerca di passaggi.

</details>

## Per approfondire

- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)
- [Self-RAG](https://arxiv.org/abs/2310.11511)

---

[← 15. Ricerca ibrida e reranking](../15-hybrid-search/README.it.md) &nbsp;·&nbsp; [17. Misurare un sistema RAG →](../17-rag-evaluation/README.it.md)
