[AI Engineer from scratch](../../../README.it.md) / [Le fondamenta che contano](../README.it.md)

# Probabilità per chi addestra modelli

Verosimiglianza, entropia e cross-entropy: da dove vengono le loss che usi ogni giorno.

[English](README.md) · Italiano &nbsp;|&nbsp; 75 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/01-the-foundations-that-matter/02-probability-for-ml/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/probability-for-ml)

## Perché ti serve

Un classificatore non risponde "gatto": risponde "gatto al 73%". Un LLM non scrive parole: produce una distribuzione sul vocabolario e ne estrae una. Se non sai da dove viene la loss, la tratti come una formula magica e non capisci perché un modello possa migliorarla e peggiorare nel compito.

## Come funziona

- **Verosimiglianza.** Quanto sono probabili i dati osservati, secondo il modello. Addestrare vuol dire cercare i parametri che la rendono massima.
- **Logaritmo.** Moltiplicare migliaia di probabilità porta a zero numerico. Il logaritmo trasforma il prodotto in somma: stessa soluzione, numeri gestibili.
- **Cross-entropy.** `-log p(risposta giusta)`, in media. Vale zero se il modello è certo e ha ragione, esplode se è certo e ha torto.
- **Bayes.** La credenza aggiornata è proporzionale a quella iniziale per l'evidenza. È il motivo per cui un evento raro resta improbabile anche dopo un segnale forte.
- **Perplexity.** L'esponenziale della cross-entropy: "tra quante alternative equiprobabili sta esitando il modello?".

## Costruiscilo

Stimiamo la probabilità di una moneta truccata massimizzando la verosimiglianza, poi scriviamo una cross-entropy numericamente stabile.

```python
import numpy as np
rng = np.random.default_rng(2)

flips = rng.random(200) < 0.7                 # a coin that lands heads 70% of the time
grid = np.linspace(0.01, 0.99, 99)
loglik = flips.sum() * np.log(grid) + (~flips).sum() * np.log(1 - grid)
print("best p on the grid:", grid[loglik.argmax()].round(2), " observed rate:", flips.mean())

def cross_entropy(logits, target):
    # subtract the max first: exp() of a large number overflows
    z = logits - logits.max(axis=-1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
    return -logp[np.arange(len(target)), target]

logits = np.array([[4.0, 0.0, 0.0],     # confident and right
                   [0.0, 0.0, 0.0],     # no idea
                   [0.0, 9.0, 0.0],     # confident and wrong
                   [1000.0, 0.0, 0.0]]) # would overflow without the shift
loss = cross_entropy(logits, np.array([0, 0, 0, 0]))
print("loss per example:", loss.round(3))
print("perplexity of 'no idea':", np.exp(loss[1]).round(2))   # 3 classes -> 3
```

Eseguilo: `python learn.py run 2`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
best p on the grid: 0.71  observed rate: 0.71
loss per example: [ 0.036  1.099  9.    -0.   ]
perplexity of 'no idea': 3.0
```

## In produzione

La loss iniziale è un test gratuito: con *K* classi bilanciate e un modello appena inizializzato deve valere circa `ln K`. Dieci classi, 2,30. Se parte da 15, c'è un errore prima ancora di addestrare. Nei framework passa sempre i logit alla loss, mai le probabilità: la versione stabile è già dentro.

## Dove si rompe

- **Softmax applicata due volte.** `CrossEntropyLoss` di PyTorch la include già. Se la aggiungi tu, il modello impara lentamente e male, senza errori.
- **Confondere probabilità e fiducia.** Un 0,9 prodotto da una rete non significa che abbia ragione 9 volte su 10. Lo garantisce solo la calibrazione.
- **Ignorare la prevalenza.** Una metrica ottima su dati bilanciati può crollare quando i positivi reali sono uno su mille.

## Esercizio: Un filtro antispam con naive Bayes

Scrivi un classificatore di testi completo usando solo conteggi e logaritmi. Le due trappole sono le parole mai viste in addestramento, che azzererebbero tutto il prodotto, e i messaggi lunghi, la cui probabilità va in underflow se non sommi i logaritmi.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 2
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Scrivi un filtro antispam naive Bayes su un dataset di SMS, usando solo conteggi e logaritmi. **È fatto quando** gestisce parole mai viste senza restituire zero e sai mostrare le 10 parole che spostano di più la decisione.

## Controlla di aver capito

**1. Un test corretto al 99% segnala una malattia che colpisce 1 persona su 10.000. Sei positivo. Quanto è probabile che tu sia malato?**

- **A.** Circa il 99%
- **B.** Circa il 50%
- **C.** Circa l'1%

<details>
<summary>Risposta</summary>

**C.** I falsi positivi tra i 9.999 sani sono circa 100, contro 1 vero positivo. La prevalenza domina.

</details>

**2. Minimizzare la cross-entropy equivale a…**

- **A.** massimizzare la verosimiglianza dei dati
- **B.** minimizzare l'accuratezza
- **C.** massimizzare l'entropia del modello

<details>
<summary>Risposta</summary>

**A.** La cross-entropy è la log-verosimiglianza media cambiata di segno.

</details>

## Per approfondire

- [Seeing Theory](https://seeing-theory.brown.edu/)
- [Christopher Olah: Visual Information Theory](https://colah.github.io/posts/2015-09-Visual-Information/)

---

[← 1. Pensare in vettori con NumPy](../01-numpy-vectors/README.it.md) &nbsp;·&nbsp; [3. Gradienti e autodiff da zero →](../03-gradients-autodiff/README.it.md)
