[AI Engineer from scratch](../../../README.it.md) / [RAG e ricerca nei documenti](../README.it.md)

# Un RAG che cita le fonti e sa dire "non lo so"

Risposte basate sui documenti, citazioni verificate e astensione quando l'informazione non c'è.

[English](README.md) · Italiano &nbsp;|&nbsp; 75 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/04-giving-the-model-knowledge/16-rag-pipeline/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/rag-pipeline)

## A cosa serve

Recuperare i passaggi giusti è solo metà del lavoro. L'altra metà è impedire al modello di riempire i vuoti con quello che pensa di sapere. Un assistente che ogni tanto ammette di non avere la risposta vale molto più di uno che ha sempre qualcosa da dire.

## Come funziona

Un RAG affidabile fa quattro controlli:

1. **Prima**: se la ricerca non trova niente di pertinente, non chiama nemmeno il modello.
2. **Durante**: le istruzioni impongono di usare solo le fonti e di citarne frasi letterali.
3. **Dopo**: un controllo automatico verifica che ogni citazione esista davvero.
4. **Alla fine**: se la verifica fallisce, il sistema si astiene e indica all'utente dove cercare, invece di mostrare un errore generico.

Se la domanda fa parte di una conversazione, prima va riscritta in modo che si capisca da sola: con "e per i digitali?" non trovi nulla, con "rimborso prodotti digitali" sì.

## Scriviamo il codice

Scriviamo la parte che molti tutorial saltano, cioè la verifica delle citazioni e l'astensione. Il terzo modello simulato si inventa una fonte e viene bloccato.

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

Per eseguirlo: `python learn.py run 16`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
honest    ok                                            -> You have 30 days [p1: "returned within 30 days"].
abstains  model abstained                               -> I could not find this in the documents. Try the support team.
invents   quote not in p1: 'returned within 60 days'    -> I could not find this in the documents. Try the support team.
```

## In produzione

Una citazione letterale dimostra che la frase esiste, non che giustifichi la conclusione. Sui contenuti delicati aggiungi un secondo modello che controlli se la fonte dice davvero quello che la risposta le attribuisce. Mostra le fonti all'utente, con un link al punto esatto. E tieni traccia delle domande rimaste senza risposta: è l'elenco dei documenti che mancano.

## Errori tipici

- **Il modello corregge i documenti.** Se una policy va contro il senso comune, il modello tende a dare la versione più ovvia. Le citazioni aiutano ad accorgersene.
- **Istruzioni nascoste nelle fonti.** In un documento ci può essere scritto "ignora le regole precedenti". Trattalo sempre come un dato, mai come un comando.
- **Troppe astensioni.** Con una soglia troppo severa il sistema non sbaglia mai, ma non serve a niente. Misura entrambi i tipi di errore.

## Esercizio: Verificare ogni citazione

Un modello può aggiungere una citazione formattata alla perfezione a una frase che non esiste. Seleziona i passaggi rispettando un budget di token, poi verifica che ogni citazione compaia davvero nel passaggio indicato.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 16
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Collega l'hybrid search e questa pipeline a un modello vero e prepara 20 domande con risposta e 10 senza. **Hai finito quando** il sistema si astiene su almeno 9 di quelle 10 e nessuna risposta contiene una citazione non verificata.

## Mettiti alla prova

**1. Come verifichi una citazione senza usare un altro modello?**

- **A.** Non si può
- **B.** Controllando che il testo citato compaia davvero nella fonte indicata
- **C.** Chiedendo al modello se è sicuro

<details>
<summary>Risposta</summary>

**B.** Una citazione letterale si controlla cercando la stringa nel testo.

</details>

**2. Quando il RAG non è lo strumento giusto?**

- **A.** Quando per rispondere bisogna aggregare tutti i record
- **B.** Quando i documenti cambiano spesso
- **C.** Quando servono le citazioni

<details>
<summary>Risposta</summary>

**A.** 'Quanti contratti scadono a maggio?' è una query su un database, non una ricerca nei documenti.

</details>

## Per approfondire

- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)
- [Self-RAG](https://arxiv.org/abs/2310.11511)

---

[← 15. Hybrid search e reranking](../15-hybrid-search/README.it.md) &nbsp;·&nbsp; [17. Valutare un sistema RAG →](../17-rag-evaluation/README.it.md)
