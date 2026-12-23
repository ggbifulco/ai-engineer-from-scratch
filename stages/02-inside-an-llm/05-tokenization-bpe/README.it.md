[AI Engineer from scratch](../../../README.it.md) / [Come funziona un LLM](../README.it.md)

# Tokenizzazione: scrivi il tuo BPE

Come si passa dal testo ai numeri, e perché l'italiano costa più dell'inglese.

[English](README.md) · Italiano &nbsp;|&nbsp; 75 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/02-inside-an-llm/05-tokenization-bpe/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/tokenization-bpe)

## A cosa serve

Il tokenizer è l'unico pezzo di un LLM che non è una rete neurale, eppure spiega molte delle sue stranezze: gli errori di spelling, i conti sbagliati, i costi che cambiano da una lingua all'altra. Paghi a token, il contesto si misura in token, i rate limit sono in token. Tanto vale sapere cosa sono.

## Come funziona

Se dividi il testo in parole il vocabolario non finisce mai; se lo dividi in caratteri le sequenze diventano lunghissime. Il **Byte Pair Encoding** è una via di mezzo: parte dai byte e unisce, un passo dopo l'altro, la coppia adiacente più frequente. Le sequenze comuni finiscono per diventare un token solo, quelle rare restano spezzate.

Il training produce un elenco ordinato di merge. Per codificare un testo nuovo li riapplichi nello stesso ordine; per decodificarlo basta concatenare i byte di ogni token.

## Scriviamo il codice

Scriviamo un tokenizer completo, lo addestriamo su un testo inglese e misuriamo quanto costa la stessa frase in italiano.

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

Per eseguirlo: `python learn.py run 5`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
 30 chars ->  16 tokens   the cost depends on the tokens
 26 chars ->  18 tokens   il costo dipende dai token
  9 chars ->  13 tokens   perché? 🚀
```

## In produzione

Usa sempre il tokenizer del modello che stai chiamando, perché ognuno ha il suo. Per stimare i costi conta i token su un campione vero dei tuoi documenti e non fidarti delle regole a spanne, soprattutto se lavori con italiano, codice e tabelle. I tokenizer usati nei modelli reali, prima di tutto, dividono il testo con un'espressione regolare: così un merge non unisce mai una parola alla punteggiatura che la segue.

## Errori tipici

- **Spazi alla fine del prompt.** Lo spazio di solito fa parte del token successivo. Se ne lasci uno in fondo, metti il modello in una situazione che ha visto poche volte.
- **Troncare per caratteri.** Se tagli un testo a metà di un carattere UTF-8 o di un token, ottieni simboli corrotti.
- **Token speciali nell'input dell'utente.** Se il testo dell'utente può contenere i marcatori di ruolo, l'utente può spacciarsi per il sistema.

## Esercizio: Token speciali e streaming

Ci sono due dettagli che ogni tokenizer vero deve gestire. I token speciali come `<|end|>` vanno riconosciuti solo quando lo decidi **tu**, mai quando compaiono nel testo di un utente. E durante lo streaming un token può finire a metà di un'emoji, quindi bisogna aspettare i byte mancanti.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 5
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Addestra il tuo BPE su due libri di pubblico dominio, uno in italiano e uno in inglese, tenendoli separati. **Hai finito quando** hai una tabella con i byte per token di ciascun tokenizer su entrambe le lingue e sai spiegare le differenze.

## Mettiti alla prova

**1. Perché un LLM sbaglia a contare le lettere di una parola?**

- **A.** Perché non conosce la parola
- **B.** Perché vede token, non caratteri
- **C.** Perché la temperatura è troppo alta

<details>
<summary>Risposta</summary>

**B.** La parola gli arriva come uno o pochi ID: le singole lettere non le vede.

</details>

**2. A cosa serve partire dai byte invece che dai caratteri?**

- **A.** A non avere mai token sconosciuti
- **B.** Ad avere sequenze più corte
- **C.** A evitare il training

<details>
<summary>Risposta</summary>

**A.** Qualsiasi testo, emoji comprese, è una sequenza di byte, e i valori possibili di un byte sono 256.

</details>

## Per approfondire

- [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909)
- [Andrej Karpathy: minbpe](https://github.com/karpathy/minbpe)

---

[← 4. Una rete neurale completa in NumPy](../../01-the-foundations-that-matter/04-neural-network/README.it.md) &nbsp;·&nbsp; [6. Embedding: rappresentare il significato con i vettori →](../06-embeddings/README.it.md)
