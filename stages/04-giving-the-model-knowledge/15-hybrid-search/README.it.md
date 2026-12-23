[AI Engineer from scratch](../../../README.it.md) / [RAG e ricerca nei documenti](../README.it.md)

# Hybrid search e reranking

BM25, vettori e un riordino finale: ogni metodo copre i punti deboli dell'altro.

[English](README.md) · Italiano &nbsp;|&nbsp; 75 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/04-giving-the-model-knowledge/15-hybrid-search/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/hybrid-search)

## A cosa serve

Gli embedding capiscono che "non riesco a entrare" riguarda il login, ma non trovano "ERR-4071". La ricerca per parole chiave fa esattamente il contrario. Se ne usi una sola, stai scegliendo a quali domande rispondere male.

## Come funziona

- **BM25** premia i documenti che contengono i termini rari della domanda. Le ripetizioni contano sempre meno e c'è una correzione per la lunghezza del testo.
- **La ricerca densa** confronta gli embedding e riconosce parafrasi e sinonimi.
- **La Reciprocal Rank Fusion** unisce le classifiche: ogni documento riceve `1 / (60 + posizione)` da ciascuna lista. Un documento piazzato discretamente in entrambe supera quello che è primo in una e non compare nell'altra.
- **Il reranker** è un modello che legge insieme domanda e passaggio, e riordina i pochi candidati rimasti.

In pratica è un imbuto: prima i metodi veloci, che pescano largo, poi quelli lenti e precisi.

## Scriviamo il codice

Scriviamo da zero BM25 e la fusione dei risultati. Per la parte densa, al posto di un modello vero, usiamo un piccolo dizionario di concetti, così l'esempio gira senza scaricare nulla.

```python
import math, re
from collections import Counter
import numpy as np

docs = ["Reset your password from the login page",
        "Error ERR-4071 means the payment card was declined",
        "How to change the shipping address of an order",
        "Refunds are issued to the original card within 5 days",
        "Two-factor sign in protects your account"]
tok = lambda s: re.findall(r"[a-z0-9-]+", s.lower())

class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.tf = [Counter(tok(d)) for d in docs]
        self.len = np.array([sum(t.values()) for t in self.tf])
        self.k1, self.b, n = k1, b, len(docs)
        df = Counter(w for t in self.tf for w in t)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
    def scores(self, q):
        norm = self.k1 * (1 - self.b + self.b * self.len / self.len.mean())
        out = np.zeros(len(self.tf))
        for w in tok(q):
            f = np.array([t[w] for t in self.tf])
            out += self.idf.get(w, 0) * f * (self.k1 + 1) / (f + norm)
        return out

concepts = [{"password", "login", "sign", "access", "account", "enter", "locked"},
            {"payment", "card", "declined", "refunds", "money", "refund"},
            {"shipping", "address", "order", "parcel", "delivery"}]
def embed(s):                                   # stand-in for a real embedding model
    v = np.array([len(c & set(tok(s))) for c in concepts], float) + 1e-3
    return v / np.linalg.norm(v)
D = np.stack([embed(d) for d in docs])

def ranking(scores): return [int(i) for i in np.argsort(-scores, kind="stable") if scores[i] > 0]
def rrf(rankings, k=60):
    s = Counter()
    for r in rankings:
        for pos, i in enumerate(r, 1): s[i] += 1 / (k + pos)
    return [i for i, _ in s.most_common()]

bm = BM25(docs)
for q in ["ERR-4071", "locked out, cannot enter"]:
    lex, den = ranking(bm.scores(q)), ranking(D @ embed(q))
    print(f"\n{q}\n  lexical : {lex[:3]}\n  dense   : {den[:3]}\n  fused   : {docs[rrf([lex, den])[0]]}")
```

La prima domanda sfugge alla ricerca densa, la seconda a BM25. Unendo le due classifiche si risolvono entrambe.

Per eseguirlo: `python learn.py run 15`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
ERR-4071
  lexical : [1]
  dense   : [3, 0, 4]
  fused   : Error ERR-4071 means the payment card was declined

locked out, cannot enter
  lexical : []
  dense   : [0, 4, 3]
  fused   : Reset your password from the login page
```

## In produzione

Per cominciare non serve un nuovo database: PostgreSQL con `pgvector` e la ricerca full-text regge tranquillamente centinaia di migliaia di chunk, con filtri e permessi scritti in SQL. Prima di cambiare modello di embedding aggiungi un reranker: di solito, a parità di lavoro, è quello che migliora di più i risultati.

## Errori tipici

- **Filtro applicato dopo la ricerca.** Chiedi 10 risultati, l'utente non è autorizzato a vederne 9 e gliene resta uno.
- **Analyzer inglese su testo italiano.** Senza uno stemming adatto, "rimborso" e "rimborsi" sono due parole diverse.
- **Indice approssimato configurato male.** HNSW può perdersi dei risultati: ogni tanto confrontalo con una ricerca esatta.

## Esercizio: Unire due classifiche ed eliminare i doppioni

I punteggi di BM25 e quelli della ricerca vettoriale sono su scale diverse, quindi si combinano le **posizioni** in classifica. Aggiungi i pesi, poi tieni solo i passaggi migliori di ogni documento: cinque chunk dello stesso PDF non sono cinque fonti.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 15
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Sul corpus della lezione precedente confronta quattro varianti: BM25, densa, ibrida e ibrida con reranker. **Hai finito quando** hai recall@5 e latenza di ognuna, più tre esempi di domande a cui risponde bene solo l'ibrida.

## Mettiti alla prova

**1. Perché per unire i risultati si usano le posizioni e non i punteggi?**

- **A.** Perché BM25 e coseno hanno scale che non si possono confrontare
- **B.** Perché è più preciso
- **C.** Perché i punteggi non sono disponibili

<details>
<summary>Risposta</summary>

**A.** Non ha senso sommare un 12,4 di BM25 a uno 0,71 di coseno, mentre le posizioni si possono combinare.

</details>

**2. Dove conviene usare un cross-encoder?**

- **A.** Su tutto l'indice
- **B.** Al posto degli embedding
- **C.** Sui primi 50-100 candidati

<details>
<summary>Risposta</summary>

**C.** Legge la domanda e il documento insieme: è accurato, ma troppo lento per milioni di testi.

</details>

## Per approfondire

- [Introduction to Information Retrieval (free book)](https://nlp.stanford.edu/IR-book/)
- [ColBERT: Efficient and Effective Passage Search](https://arxiv.org/abs/2004.12832)

---

[← 14. Chunking: dividere i documenti senza perdere il senso](../14-chunking/README.it.md) &nbsp;·&nbsp; [16. Un RAG che cita le fonti e sa dire "non lo so" →](../16-rag-pipeline/README.it.md)
