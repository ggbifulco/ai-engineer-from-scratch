[AI Engineer from scratch](../../../README.it.md) / [Dentro un LLM](../README.it.md)

# Tokenizzazione: costruisci un BPE

Come il testo diventa numeri, e perché l'italiano costa più dell'inglese.

[English](README.md) · Italiano &nbsp;|&nbsp; 75 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/02-inside-an-llm/05-tokenization-bpe/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/tokenization-bpe)

## Perché ti serve

Il tokenizer è l'unica parte di un LLM che non è una rete neurale, ed è responsabile di una quantità sorprendente di stranezze: errori di ortografia, aritmetica incerta, costi diversi tra lingue. Paghi a token, il contesto si misura in token, i limiti sono in token. Conviene sapere cosa sono.

## Come funziona

Dividere per parole produce un vocabolario infinito, dividere per caratteri produce sequenze lunghissime. Il **Byte Pair Encoding** sta nel mezzo: parte dai byte e unisce ripetutamente la coppia adiacente più frequente. Le sequenze comuni diventano un token solo, quelle rare restano spezzate.

L'addestramento produce una lista ordinata di fusioni. Codificare un testo nuovo vuol dire riapplicarle nello stesso ordine. Decodificare vuol dire concatenare i byte di ogni token.

## Costruiscilo

Un tokenizer completo. Lo addestriamo su testo inglese e misuriamo quanto costa la stessa frase in italiano.

```python
from collections import Counter

class BPE:
    def __init__(self): self.merges, self.vocab = {}, {i: bytes([i]) for i in range(256)}

    @staticmethod
    def _merge(ids, pair, new):
        out, i = [], 0
        while i < len(ids):
            if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
                out.append(new); i += 2
            else:
                out.append(ids[i]); i += 1
        return out

    def train(self, text, n_merges):
        ids = list(text.encode("utf-8"))
        for new in range(256, 256 + n_merges):
            pairs = Counter(zip(ids, ids[1:]))
            if not pairs: break
            pair = pairs.most_common(1)[0][0]
            self.merges[pair] = new
            self.vocab[new] = self.vocab[pair[0]] + self.vocab[pair[1]]
            ids = self._merge(ids, pair, new)

    def encode(self, text):
        ids = list(text.encode("utf-8"))
        while len(ids) > 1:
            # apply the earliest-learned merge that is available
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges: break
            ids = self._merge(ids, pair, self.merges[pair])
        return ids

    def decode(self, ids):
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

corpus = ("the model reads the text and the text becomes tokens. "
          "the cost of the request depends on the number of tokens in the request. ") * 20
tok = BPE(); tok.train(corpus, 120)

for s in ["the cost depends on the tokens", "il costo dipende dai token", "perché? 🚀"]:
    ids = tok.encode(s)
    assert tok.decode(ids) == s                     # lossless, even on unseen text
    print(f"{len(s):3d} chars -> {len(ids):3d} tokens   {s}")
```

Eseguilo: `python learn.py run 5`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
 30 chars ->  16 tokens   the cost depends on the tokens
 26 chars ->  18 tokens   il costo dipende dai token
  9 chars ->  13 tokens   perché? 🚀
```

## In produzione

Usa sempre il tokenizer del modello che chiami: sono incompatibili tra loro. Per stimare i costi, conta i token su un campione reale dei tuoi documenti invece di usare regole a occhio, soprattutto con italiano, codice e tabelle. I tokenizer industriali dividono prima il testo con un'espressione regolare, così una fusione non attraversa mai il confine tra una parola e la punteggiatura.

## Dove si rompe

- **Spazi finali nel prompt.** Lo spazio fa spesso parte del token successivo: lasciarne uno in fondo mette il modello in una situazione che ha visto di rado.
- **Tagliare per caratteri.** Troncare un testo a metà di un token o di un carattere UTF-8 introduce simboli corrotti.
- **Token speciali negli input utente.** Se il testo dell'utente può contenere i marcatori di ruolo, può fingere di essere il sistema.

## Esercizio: Token speciali e streaming

Due dettagli che ogni tokenizer vero deve gestire. I token speciali come `<|end|>` vanno riconosciuti solo quando lo permetti **tu**, mai quando compaiono nel testo di un utente. E in streaming un token può finire a metà di un'emoji: bisogna aspettare i byte mancanti.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 5
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Addestra il tuo BPE su un libro italiano di pubblico dominio e uno inglese, separatamente. **È fatto quando** hai una tabella con i byte per token di ciascun tokenizer su entrambe le lingue e sai spiegare la differenza.

## Controlla di aver capito

**1. Perché un LLM sbaglia a contare le lettere di una parola?**

- **A.** Non conosce la parola
- **B.** Vede token, non caratteri
- **C.** La temperatura è troppo alta

<details>
<summary>Risposta</summary>

**B.** La parola arriva come uno o pochi identificativi: le lettere non sono visibili direttamente.

</details>

**2. Partire dai byte invece che dai caratteri serve a…**

- **A.** non avere mai token sconosciuti
- **B.** avere sequenze più corte
- **C.** evitare l'addestramento

<details>
<summary>Risposta</summary>

**A.** Qualsiasi testo, emoji comprese, è una sequenza di 256 byte possibili.

</details>

## Per approfondire

- [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909)
- [Andrej Karpathy: minbpe](https://github.com/karpathy/minbpe)

---

[← 4. Una rete neurale completa in NumPy](../../01-the-foundations-that-matter/04-neural-network/README.it.md) &nbsp;·&nbsp; [6. Embedding: il significato come posizione →](../06-embeddings/README.it.md)
