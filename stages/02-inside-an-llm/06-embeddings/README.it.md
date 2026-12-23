[AI Engineer from scratch](../../../README.it.md) / [Dentro un LLM](../README.it.md)

# Embedding: il significato come posizione

Dal contesto ai vettori, dalla similarità alla ricerca semantica.

[English](README.md) · Italiano &nbsp;|&nbsp; 80 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/02-inside-an-llm/06-embeddings/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/embeddings)

## Perché ti serve

Un computer vede "auto" e "macchina" come due stringhe senza nulla in comune. Un embedding le mette vicine in uno spazio, e da quel momento "cercare per significato", raggruppare ticket simili o trovare duplicati diventano problemi di geometria.

## Come funziona

Il principio è semplice: parole usate negli stessi contesti hanno significati simili. Puoi arrivarci contando chi compare accanto a chi e comprimendo la tabella, oppure addestrando una rete a prevedere il contesto. I modelli moderni per frasi aggiungono un addestramento **contrastivo**: coppie con lo stesso significato vengono avvicinate, tutte le altre del batch allontanate.

Per confrontare due vettori si usa quasi sempre la similarità coseno. Il valore assoluto non dice molto, conta l'ordinamento: 0,62 può essere un'ottima corrispondenza per un modello e una pessima per un altro.

## Costruiscilo

Embedding da zero con conteggi, PMI (quanto due parole compaiono insieme più del caso) e SVD.

```python
import numpy as np, random
random.seed(0)

# A tiny synthetic language: animals and vehicles live in different contexts
animals, vehicles = ["cat", "dog", "horse"], ["car", "truck", "van"]
patterns = [("the {} eats food at home", animals), ("the {} sleeps near the fire", animals),
            ("the {} needs fuel and tyres", vehicles), ("the {} stops at the garage", vehicles)]
corpus = []
for _ in range(600):
    text, words = random.choice(patterns)
    corpus.append(text.format(random.choice(words)).split())

vocab = sorted({w for s in corpus for w in s}); ix = {w: i for i, w in enumerate(vocab)}
C = np.zeros((len(vocab), len(vocab)))
for s in corpus:
    for i, w in enumerate(s):
        for j in range(max(0, i - 3), min(len(s), i + 4)):
            if i != j: C[ix[w], ix[s[j]]] += 1

P = C / C.sum()
expected = P.sum(1, keepdims=True) @ P.sum(0, keepdims=True)
with np.errstate(divide="ignore"):
    ppmi = np.maximum(0, np.log(P / expected))       # keep only positive associations
U, S, _ = np.linalg.svd(ppmi)
E = U[:, :8] * S[:8] ** 0.5
E /= np.linalg.norm(E, axis=1, keepdims=True)        # unit length: dot product = cosine

def nearest(word, k=3):
    sims = E @ E[ix[word]]
    return [(vocab[i], round(float(sims[i]), 2)) for i in sims.argsort()[::-1] if vocab[i] != word][:k]

print("cat ->", nearest("cat", 2))
print("car ->", nearest("car", 2))
assert {w for w, _ in nearest("cat", 2)} == {"dog", "horse"}
```

Eseguilo: `python learn.py run 6`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
cat -> [('dog', 0.99), ('horse', 0.98)]
car -> [('van', 1.0), ('truck', 1.0)]
```

## In produzione

Nessuno addestra embedding da zero per un prodotto: si parte da un modello già pronto e si valuta **sui propri dati**. Bastano 50 coppie domanda → documento corretto per scegliere tra tre modelli meglio di qualsiasi classifica pubblica. Controlla anche lingua supportata, lunghezza massima in ingresso e prefissi richiesti: alcuni modelli vogliono istruzioni diverse per domande e documenti.

## Dove si rompe

- **Testo troncato in silenzio.** Oltre la lunghezza massima il resto viene ignorato, senza avvisi.
- **Codici e nomi propri.** "Errore E-4071" è quasi invisibile a un embedding. Per quello serve la ricerca lessicale.
- **Soglie fisse.** Una soglia di 0,8 copiata da un tutorial non significa nulla per il tuo modello.

## Esercizio: Una ricerca che non si ripete

La ricerca per coseno restituisce spesso cinque copie della stessa risposta. Scrivi la ricerca, poi riordinala con la *maximal marginal relevance*: a ogni passo scegli l'elemento rilevante **e** diverso da quelli già scelti.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 6
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Raccogli 100 domande frequenti di un sito che conosci e costruisci una ricerca semantica con un modello open. **È fatto quando** hai 30 domande riformulate con la risposta attesa e sai dire in quante la risposta giusta è tra le prime tre.

## Controlla di aver capito

**1. Hai cambiato modello di embedding. Cosa fai con i vettori già indicizzati?**

- **A.** Li tieni: lo spazio è universale
- **B.** Li normalizzi
- **C.** Li ricalcoli tutti

<details>
<summary>Risposta</summary>

**C.** Ogni modello ha il proprio spazio: confrontare vettori di modelli diversi non ha senso.

</details>

**2. Perché 'aumentare il prezzo' e 'ridurre il prezzo' risultano spesso vicini?**

- **A.** Compaiono in contesti simili
- **B.** Hanno la stessa lunghezza
- **C.** È un bug del database

<details>
<summary>Risposta</summary>

**A.** Gli embedding catturano l'argomento meglio della polarità. Per distinguerle serve un reranker o una regola.

</details>

## Per approfondire

- [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781)
- [Sentence Transformers documentation](https://www.sbert.net/)

---

[← 5. Tokenizzazione: costruisci un BPE](../05-tokenization-bpe/README.it.md) &nbsp;·&nbsp; [7. L'attenzione, un tensore alla volta →](../07-attention/README.it.md)
