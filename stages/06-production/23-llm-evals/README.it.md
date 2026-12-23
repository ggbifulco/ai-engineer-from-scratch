[AI Engineer from scratch](../../../README.it.md) / [Produzione](../README.it.md)

# Valutare applicazioni LLM

Controlli in codice, giudici calibrati e confronti che reggono.

[English](README.md) · Italiano &nbsp;|&nbsp; 75 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/06-production/23-llm-evals/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/llm-evals)

## Perché ti serve

Con il software normale un test dice sì o no. Con un LLM la stessa domanda ha mille risposte accettabili e l'ingresso è infinito. Chi non costruisce valutazioni finisce per leggere dieci risposte prima di ogni rilascio e sperare.

## Come funziona

Comincia dagli errori, non dalle metriche. Leggi 50 risposte reali, annota cosa non va con parole tue, raggruppa. Le categorie più frequenti diventano i tuoi criteri. Poi scegli lo strumento più semplice che li misura:

1. **Codice**: formato, lunghezza, presenza di una fonte, numeri che tornano.
2. **Giudice LLM**: un criterio per volta, esito sì/no con motivazione. Le scale da 1 a 10 producono rumore.
3. **Persone**: per calibrare il giudice e per i casi dubbi.

Calibrare vuol dire confrontare il giudice con etichette umane. L'accordo grezzo inganna quando quasi tutto è "ok": il **kappa di Cohen** toglie l'accordo dovuto al caso.

## Costruiscilo

Due giudici con lo stesso accordo grezzo ma valore opposto, e un confronto appaiato tra due versioni.

```python
from math import comb

def agreement(human, judge): return sum(h == j for h, j in zip(human, judge)) / len(human)
def kappa(human, judge):
    po, n = agreement(human, judge), len(human)
    pe = sum((human.count(c) / n) * (judge.count(c) / n) for c in {0, 1})
    return (po - pe) / (1 - pe) if pe < 1 else 0.0

human = [1] * 90 + [0] * 10                      # 10 bad answers out of 100
lazy  = [1] * 100                                # approves everything
sharp = [1] * 83 + [0] * 7 + [0] * 7 + [1] * 3   # some false alarms, catches 7 of 10
for name, j in {"lazy": lazy, "sharp": sharp}.items():
    caught = sum(h == 0 and x == 0 for h, x in zip(human, j)) / 10
    print(f"{name:5s} agreement {agreement(human, j):.0%}  kappa {kappa(human, j):.2f}  bad answers caught {caught:.0%}")

def sign_test(old, new):
    """Paired comparison on the same cases: only the cases that changed carry information."""
    wins = sum(n > o for o, n in zip(old, new)); losses = sum(n < o for o, n in zip(old, new))
    n = wins + losses
    p = min(1, 2 * sum(comb(n, k) for k in range(max(wins, losses), n + 1)) / 2 ** n) if n else 1
    return wins, losses, p

old = [1] * 70 + [0] * 30
print("small gain ", sign_test(old, [1] * 67 + [0] * 3 + [1] * 7 + [0] * 23))
print("solid gain ", sign_test(old, [1] * 68 + [0] * 2 + [1] * 14 + [0] * 16))
```

Il giudice pigro è d'accordo al 90% e non serve a nulla. Nel confronto, 7 miglioramenti contro 3 peggioramenti non bastano per escludere il caso; 14 contro 2 sì.

Eseguilo: `python learn.py run 23`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
lazy  agreement 90%  kappa 0.00  bad answers caught 0%
sharp agreement 90%  kappa 0.53  bad answers caught 70%
small gain  (7, 3, 0.34375)
solid gain  (14, 2, 0.004180908203125)
```

## In produzione

Tieni tre insiemi: uno piccolo e veloce che blocca le modifiche in CI, uno ampio prima dei rilasci, uno alimentato dal traffico reale. Per gli agenti valuta il **risultato finale** (l'ordine è stato davvero annullato?) e, separatamente, il percorso. Le classifiche pubbliche servono a scegliere i modelli da provare, non a decidere quale usare.

## Dove si rompe

- **Punteggi troppo alti.** Un insieme che passa al 100% non insegna più nulla. Aggiungi casi difficili.
- **Il giudice premia la lunghezza.** Risposte prolisse sembrano migliori. Controlla la correlazione.
- **Prompt di valutazione che cambia insieme al prodotto.** I numeri di oggi e di ieri non sono più confrontabili.

## Esercizio: Un giudice senza un lato preferito

I giudici LLM tendono a preferire la risposta mostrata per prima. Chiedi due volte scambiando l'ordine e conta una vittoria solo se i verdetti concordano. Poi riporta la percentuale con un intervallo, perché 12 su 20 dimostra ben poco.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 23
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Costruisci la valutazione per una funzione LLM reale: 50 casi, due controlli in codice, un giudice. **È fatto quando** il giudice raggiunge un kappa di almeno 0,6 con le tue etichette e la suite gira in CI.

## Controlla di aver capito

**1. Quando usare un LLM come giudice?**

- **A.** Sempre
- **B.** Per tutto ciò che è numerico
- **C.** Quando un controllo in codice non può esprimere il criterio, e dopo averlo calibrato

<details>
<summary>Risposta</summary>

**C.** Il codice è gratuito e deterministico. Il giudice va prima confrontato con etichette umane.

</details>

**2. In un confronto A contro B, il giudice preferisce spesso la prima risposta. Che fai?**

- **A.** Valuti due volte invertendo l'ordine
- **B.** Metti sempre la nuova versione per prima
- **C.** Aumenti la temperatura

<details>
<summary>Risposta</summary>

**A.** Conti solo le vittorie che resistono allo scambio.

</details>

## Per approfondire

- [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685)
- [Hamel Husain: Your AI Product Needs Evals](https://hamel.dev/blog/posts/evals/)

---

[← 22. Prompt injection: difendersi per progetto](../../05-agents-that-act/22-prompt-injection/README.it.md) &nbsp;·&nbsp; [24. Fine-tuning con LoRA →](../24-lora-finetuning/README.it.md)
