[AI Engineer from scratch](../../../README.it.md) / [Le basi che servono davvero](../README.it.md)

# La probabilità che serve nel machine learning

Verosimiglianza, entropia e cross-entropy: da dove arrivano le loss che usi tutti i giorni.

[English](README.md) · Italiano &nbsp;|&nbsp; 75 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/01-the-foundations-that-matter/02-probability-for-ml/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/probability-for-ml)

## A cosa serve

Un classificatore non risponde "gatto", risponde "gatto al 73%". E un LLM non scrive parole: calcola una distribuzione di probabilità sul vocabolario e ne estrae una. Se non sai da dove arriva la loss, la usi come una formula magica e non riesci a spiegarti perché a volte migliora mentre il modello fa peggio il suo lavoro.

## Come funziona

- **Verosimiglianza.** Misura quanto sono probabili, secondo il modello, i dati che hai osservato. Fare training significa cercare i parametri che la rendono più alta possibile.
- **Logaritmo.** Moltiplicando migliaia di probabilità si arriva a un numero così piccolo che il computer lo arrotonda a zero. Con il logaritmo il prodotto diventa una somma: la soluzione è la stessa, ma i numeri restano gestibili.
- **Cross-entropy.** È la media di `-log p(risposta giusta)`. Vale zero quando il modello è sicuro e ha ragione, cresce a dismisura quando è sicuro e ha torto.
- **Bayes.** Quello che credi dopo aver visto un dato dipende sia dal dato sia da quello che credevi prima. Ecco perché un evento raro resta poco probabile anche davanti a un segnale forte.
- **Perplexity.** È l'esponenziale della cross-entropy e si legge così: tra quante alternative ugualmente probabili è indeciso il modello?

## Scriviamo il codice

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

Per eseguirlo: `python learn.py run 2`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
best p on the grid: 0.71  observed rate: 0.71
loss per example: [ 0.036  1.099  9.    -0.   ]
perplexity of 'no idea': 3.0
```

## In produzione

Il valore iniziale della loss è un controllo che non costa nulla: con *K* classi bilanciate e un modello appena inizializzato deve essere circa `ln K`, quindi 2,30 con dieci classi. Se parte da 15, c'è un errore ancora prima di iniziare il training. Nei framework passa sempre alla loss i logit, mai le probabilità: la versione stabile è già implementata lì dentro.

## Errori tipici

- **Softmax applicata due volte.** La `CrossEntropyLoss` di PyTorch la include già. Se la aggiungi anche tu, il modello impara poco e male, e non vedi nessun errore.
- **Scambiare la probabilità per affidabilità.** Se una rete dice 0,9, non vuol dire che abbia ragione 9 volte su 10. Questo vale solo se il modello è calibrato.
- **Dimenticare quanto è raro l'evento.** Una metrica ottima su dati bilanciati può crollare quando nella realtà i positivi sono uno su mille.

## Esercizio: Un filtro antispam con naive Bayes

Scrivi un classificatore di testi completo usando solo conteggi e logaritmi. Le trappole sono due: le parole mai viste nel training, che azzererebbero l'intero prodotto, e i messaggi lunghi, la cui probabilità va in underflow se non sommi i logaritmi.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 2
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Scrivi un filtro antispam naive Bayes su un dataset di SMS, usando soltanto conteggi e logaritmi. **Hai finito quando** il filtro gestisce le parole mai viste senza restituire zero e sai mostrare le 10 parole che pesano di più sulla decisione.

## Mettiti alla prova

**1. Un test accurato al 99% segnala una malattia che colpisce 1 persona su 10.000. Risulti positivo: quanto è probabile che tu sia davvero malato?**

- **A.** Circa il 99%
- **B.** Circa il 50%
- **C.** Circa l'1%

<details>
<summary>Risposta</summary>

**C.** Tra i 9.999 sani ci sono circa 100 falsi positivi, contro un solo vero positivo. A contare è soprattutto quanto è rara la malattia.

</details>

**2. Minimizzare la cross-entropy equivale a…**

- **A.** massimizzare la verosimiglianza dei dati
- **B.** minimizzare l'accuracy
- **C.** massimizzare l'entropia del modello

<details>
<summary>Risposta</summary>

**A.** La cross-entropy è la log-verosimiglianza media cambiata di segno.

</details>

## Per approfondire

- [Seeing Theory](https://seeing-theory.brown.edu/)
- [Christopher Olah: Visual Information Theory](https://colah.github.io/posts/2015-09-Visual-Information/)

---

[← 1. NumPy: ragionare per vettori](../01-numpy-vectors/README.it.md) &nbsp;·&nbsp; [3. Gradienti e autodiff da zero →](../03-gradients-autodiff/README.it.md)
