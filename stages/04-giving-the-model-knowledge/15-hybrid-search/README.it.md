[AI Engineer from scratch](../../../README.it.md) / [Dare conoscenza al modello](../README.it.md)

# Ricerca ibrida e reranking

BM25 più vettori più un riordino finale: ognuno copre i punti ciechi dell'altro.

[English](README.md) · Italiano &nbsp;|&nbsp; 75 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/04-giving-the-model-knowledge/15-hybrid-search/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/hybrid-search)

## Perché ti serve

Gli embedding capiscono che "non riesco a entrare" riguarda il login, ma non trovano "ERR-4071". La ricerca per parole fa l'opposto. Usarne una sola significa scegliere quali domande sbagliare.

## Come funziona

- **BM25** premia i termini rari presenti nel documento, con rendimenti decrescenti per le ripetizioni e una correzione per la lunghezza.
- **Ricerca densa** confronta embedding e coglie parafrasi e sinonimi.
- **Reciprocal Rank Fusion** unisce le classifiche: ogni documento riceve `1 / (60 + posizione)` da ciascuna lista. Chi è discreto in entrambe batte chi è primo in una e assente nell'altra.
- **Reranker**: un modello che legge domanda e passaggio insieme e riordina i pochi candidati rimasti.

Lo schema è un imbuto: metodi veloci e larghi prima, lenti e precisi dopo.

## Costruiscilo

BM25 e fusione da zero. Per la parte densa usiamo un piccolo dizionario di concetti al posto di un vero modello, così l'esempio gira senza download.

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

La prima domanda è invisibile alla ricerca densa, la seconda a BM25. La fusione le risolve entrambe.

Eseguilo: `python learn.py run 15`. Sulla CPU di un portatile stampa (i tempi cambiano):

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

Non serve un database nuovo per iniziare: PostgreSQL con `pgvector` e la ricerca full-text gestisce benissimo centinaia di migliaia di frammenti, con filtri e permessi in SQL. Aggiungi un reranker prima di cambiare modello di embedding: di solito è il miglioramento più grande a parità di sforzo.

## Dove si rompe

- **Filtro applicato dopo la ricerca.** Chiedi 10 risultati, 9 non sono accessibili all'utente, ne resta uno.
- **Tokenizzazione inglese su testo italiano.** Senza stemming adatto "rimborso" e "rimborsi" sono parole diverse.
- **Indice approssimato mal configurato.** HNSW può perdere risultati: confronta ogni tanto con la ricerca esatta.

## Esercizio: Fondi le classifiche, poi elimina i doppioni

I punteggi di BM25 e della ricerca densa vivono su scale diverse, quindi si combinano le **posizioni**. Aggiungi i pesi, poi tieni solo i passaggi migliori per documento: cinque chunk dello stesso PDF non sono cinque fonti.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 15
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Sul corpus della lezione precedente confronta quattro varianti: BM25, densa, ibrida, ibrida con reranker. **È fatto quando** hai recall a 5 e latenza di ciascuna e tre esempi di domande risolte solo dall'ibrida.

## Controlla di aver capito

**1. Perché la fusione usa le posizioni e non i punteggi?**

- **A.** Perché BM25 e coseno hanno scale non confrontabili
- **B.** Perché è più preciso
- **C.** Perché i punteggi non sono disponibili

<details>
<summary>Risposta</summary>

**A.** Un 12,4 di BM25 e uno 0,71 di coseno non si possono sommare; una posizione sì.

</details>

**2. Dove va messo un cross-encoder?**

- **A.** Su tutto l'indice
- **B.** Al posto degli embedding
- **C.** Sui primi 50-100 candidati

<details>
<summary>Risposta</summary>

**C.** Legge domanda e documento insieme: è accurato ma troppo lento per milioni di testi.

</details>

## Per approfondire

- [Introduction to Information Retrieval (free book)](https://nlp.stanford.edu/IR-book/)
- [ColBERT: Efficient and Effective Passage Search](https://arxiv.org/abs/2004.12832)

---

[← 14. Spezzare i documenti senza spezzare il senso](../14-chunking/README.it.md) &nbsp;·&nbsp; [16. RAG con citazioni e il coraggio di dire 'non lo so' →](../16-rag-pipeline/README.it.md)
