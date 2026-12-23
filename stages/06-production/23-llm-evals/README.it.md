[AI Engineer from scratch](../../../README.it.md) / [In produzione](../README.it.md)

# Valutare le applicazioni LLM

Controlli in codice, giudici calibrati e confronti di cui ti puoi fidare.

[English](README.md) · Italiano &nbsp;|&nbsp; 75 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/06-production/23-llm-evals/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/llm-evals)

## A cosa serve

Con il software tradizionale un test passa o fallisce. Con un LLM la stessa domanda ha mille risposte accettabili e gli input possibili sono infiniti. Chi non costruisce delle eval finisce per leggere dieci risposte prima di ogni release e incrociare le dita.

## Come funziona

Parti dagli errori, non dalle metriche. Leggi 50 risposte reali, scrivi con parole tue che cosa non va e raggruppa le note: le categorie più frequenti saranno i tuoi criteri. Per ognuna scegli poi lo strumento più semplice che riesce a misurarla:

1. **Codice**: formato, lunghezza, presenza di una fonte, numeri che tornano.
2. **Giudice LLM**: un criterio alla volta, con esito sì/no e motivazione. Le scale da 1 a 10 producono soprattutto rumore.
3. **Persone**: per calibrare il giudice e per i casi dubbi.

Calibrare significa confrontare il giudice con etichette assegnate da persone. Quando quasi tutto è "ok", la percentuale di accordo inganna: il **kappa di Cohen** elimina la parte dovuta al caso.

## Scriviamo il codice

Confrontiamo due giudici con la stessa percentuale di accordo ma di utilità opposta, poi facciamo un confronto a coppie tra due versioni.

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

Il giudice pigro è d'accordo nel 90% dei casi e non serve a niente. Nel confronto, 7 miglioramenti contro 3 peggioramenti possono essere un caso; 14 contro 2 no.

Per eseguirlo: `python learn.py run 23`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
lazy  agreement 90%  kappa 0.00  bad answers caught 0%
sharp agreement 90%  kappa 0.53  bad answers caught 70%
small gain  (7, 3, 0.34375)
solid gain  (14, 2, 0.004180908203125)
```

## In produzione

Tieni tre dataset: uno piccolo e veloce, che in CI blocca le modifiche sbagliate, uno ampio da usare prima delle release e uno alimentato dal traffico reale. Per gli agenti valuta il **risultato finale** (l'ordine è stato davvero annullato?) e, separatamente, i passi fatti per arrivarci. Le classifiche pubbliche servono a scegliere quali modelli provare, non quale adottare.

## Errori tipici

- **Punteggi troppo alti.** Un dataset che passa al 100% non ti insegna più niente. Aggiungi casi difficili.
- **Un giudice che premia la lunghezza.** Le risposte prolisse sembrano migliori: controlla se punteggio e lunghezza vanno di pari passo.
- **Prompt di valutazione che cambia insieme al prodotto.** I numeri di oggi non sono più confrontabili con quelli di ieri.

## Esercizio: Un giudice LLM che non preferisce la prima risposta

I giudici LLM tendono a preferire la risposta che leggono per prima. Fai la domanda due volte invertendo l'ordine e conta una vittoria solo quando i due verdetti coincidono. Poi riporta la percentuale con il suo intervallo di confidenza, perché 12 su 20 dimostra ben poco.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 23
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Prepara le eval per una funzionalità LLM reale: 50 casi, due controlli in codice e un giudice. **Hai finito quando** il giudice raggiunge un kappa di almeno 0,6 rispetto alle tue etichette e la suite gira in CI.

## Mettiti alla prova

**1. Quando conviene usare un LLM come giudice?**

- **A.** Sempre
- **B.** Per tutto quello che è numerico
- **C.** Quando il criterio non si può esprimere in codice, e solo dopo averlo calibrato

<details>
<summary>Risposta</summary>

**C.** Un controllo in codice è gratuito e deterministico. Un giudice LLM va prima confrontato con le etichette assegnate da persone.

</details>

**2. In un confronto tra A e B, il giudice preferisce spesso la prima risposta. Cosa fai?**

- **A.** Valuti due volte, invertendo l'ordine
- **B.** Metti sempre per prima la versione nuova
- **C.** Alzi la temperatura

<details>
<summary>Risposta</summary>

**A.** Conti solo le vittorie che restano tali anche dopo aver invertito l'ordine.

</details>

## Per approfondire

- [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685)
- [Hamel Husain: Your AI Product Needs Evals](https://hamel.dev/blog/posts/evals/)

---

[← 22. Prompt injection: come difendersi](../../05-agents-that-act/22-prompt-injection/README.it.md) &nbsp;·&nbsp; [24. Fine-tuning con LoRA →](../24-lora-finetuning/README.it.md)
