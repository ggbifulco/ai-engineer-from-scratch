[AI Engineer from scratch](../../../README.it.md) / [Come funziona un LLM](../README.it.md)

# Embedding: rappresentare il significato con i vettori

Come si ricavano dal contesto, come si confrontano e come si usano per la ricerca semantica.

[English](README.md) · Italiano &nbsp;|&nbsp; 80 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/02-inside-an-llm/06-embeddings/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/embeddings)

## A cosa serve

Per un computer "auto" e "macchina" sono due stringhe che non hanno niente in comune. Un embedding le mette vicine nello stesso spazio, e a quel punto cercare per significato, raggruppare ticket simili o trovare duplicati diventano problemi di geometria.

## Come funziona

L'idea di partenza è che le parole usate negli stessi contesti abbiano significati simili. Puoi arrivarci contando quali parole compaiono vicine e comprimendo la tabella che ne esce, oppure addestrando una rete a prevedere il contesto. I modelli di oggi, pensati per frasi intere, aggiungono un training **contrastivo**, che avvicina le coppie con lo stesso significato e allontana tutte le altre del batch.

Per confrontare due vettori si usa quasi sempre la cosine similarity. Non guardare troppo il valore assoluto, guarda l'ordine dei risultati: 0,62 può essere un'ottima corrispondenza per un modello e una pessima per un altro.

## Scriviamo il codice

Costruiamo gli embedding da zero con i conteggi, la PMI (che misura quanto due parole compaiono insieme più spesso di quanto farebbero per caso) e la SVD.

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

Per eseguirlo: `python learn.py run 6`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
cat -> [('dog', 0.99), ('horse', 0.98)]
car -> [('van', 1.0), ('truck', 1.0)]
```

## In produzione

Per un prodotto nessuno addestra embedding da zero: si prende un modello già pronto e lo si valuta **sui propri dati**. Con 50 coppie formate da una domanda e dal documento giusto scegli tra tre modelli meglio di quanto faresti con qualsiasi classifica pubblica. Controlla anche le lingue supportate, la lunghezza massima dell'input e i prefissi richiesti, perché alcuni modelli vogliono istruzioni diverse per le domande e per i documenti.

## Errori tipici

- **Testo troncato senza avviso.** Tutto quello che supera la lunghezza massima viene ignorato, e nessuno te lo dice.
- **Codici e nomi propri.** Un embedding coglie poco o nulla di "Errore E-4071". In questi casi serve la ricerca per parole chiave.
- **Soglie copiate.** Uno 0,8 preso da un tutorial non vuol dire niente per il tuo modello.

## Esercizio: Una ricerca senza risultati ripetuti

La ricerca per cosine similarity restituisce spesso cinque copie della stessa risposta. Scrivi la ricerca, poi riordina i risultati con la *maximal marginal relevance*: a ogni passo scegli un elemento rilevante **e** diverso da quelli già scelti.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 6
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Raccogli 100 FAQ da un sito che conosci e costruisci una ricerca semantica con un modello open. **Hai finito quando** hai 30 domande riformulate, ognuna con la risposta attesa, e sai dire in quanti casi quella giusta è tra le prime tre.

## Mettiti alla prova

**1. Hai cambiato modello di embedding. Cosa fai con i vettori già indicizzati?**

- **A.** Li tieni, tanto lo spazio è universale
- **B.** Li normalizzi
- **C.** Li ricalcoli tutti

<details>
<summary>Risposta</summary>

**C.** Ogni modello ha il suo spazio, quindi confrontare vettori di modelli diversi non ha senso.

</details>

**2. Perché 'aumentare il prezzo' e 'ridurre il prezzo' risultano spesso vicini?**

- **A.** Perché compaiono in contesti simili
- **B.** Perché hanno la stessa lunghezza
- **C.** Per un bug del database

<details>
<summary>Risposta</summary>

**A.** Gli embedding colgono bene l'argomento, meno bene il verso della frase. Per distinguerle serve un reranker o una regola.

</details>

## Per approfondire

- [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781)
- [Sentence Transformers documentation](https://www.sbert.net/)

---

[← 5. Tokenizzazione: scrivi il tuo BPE](../05-tokenization-bpe/README.it.md) &nbsp;·&nbsp; [7. L'attention, un tensore alla volta →](../07-attention/README.it.md)
