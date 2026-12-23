[AI Engineer from scratch](../../../README.it.md) / [Governare il modello](../README.it.md)

# Costo e latenza: fare i conti prima

Token, cache, instradamento e batch: ridurre la spesa senza perdere qualità.

[English](README.md) · Italiano &nbsp;|&nbsp; 55 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/03-steering-the-model/13-llm-cost-latency/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/llm-cost-latency)

## Perché ti serve

Un prototipo da 5 euro al giorno diventa una voce di bilancio quando arrivano gli utenti. Il costo non è un problema da risolvere dopo: dipende da scelte di architettura che più tardi saranno difficili da cambiare. La buona notizia è che si calcola con un'aritmetica semplicissima.

## Come funziona

Il costo è `token_in × prezzo_in + token_out × prezzo_out`, con i token in uscita tipicamente molto più cari. La latenza ha due parti: il **tempo al primo token**, legato all'ingresso, e il **tempo per token**, legato all'uscita.

Le leve, dalla più semplice:

1. **Togliere** contesto inutile e accorciare le risposte.
2. **Cache del prefisso** per istruzioni e documenti ripetuti.
3. **Instradare**: modello piccolo di base, grande solo quando serve.
4. **Batch** asincrono, spesso scontato, per tutto ciò che può aspettare.
5. **Streaming**: non riduce il costo, ma l'attesa percepita sì.

## Costruiscilo

Un simulatore per confrontare strategie prima di scrivere codice. I prezzi sono inventati: sostituiscili con il listino del tuo fornitore.

```python
from dataclasses import dataclass

@dataclass
class Model:
    price_in: float; price_out: float     # per million tokens, illustrative numbers
    success: float                        # share of tasks solved, from YOUR evaluation

SMALL, LARGE = Model(0.5, 2.5, 0.80), Model(5.0, 25.0, 0.96)
CACHED = 0.1                              # cached input billed at 10%, check your provider

def call_cost(m, fixed, variable, out, cache=False):
    fixed_price = m.price_in * (CACHED if cache else 1)
    return (fixed * fixed_price + variable * m.price_in + out * m.price_out) / 1e6

def report(name, cost, success):
    print(f"{name:30s} {cost * 1000:7.2f} per 1k tasks   success {success:.1%}   "
          f"per 1k successes {cost / success * 1000:7.2f}")

task = dict(fixed=6000, variable=500, out=400)
report("large", call_cost(LARGE, **task), LARGE.success)
report("large + cache", call_cost(LARGE, **task, cache=True), LARGE.success)
report("small + cache", call_cost(SMALL, **task, cache=True), SMALL.success)

# Cascade: try small, a checker escalates failures. The checker is not perfect.
caught, false_alarm = 0.9, 0.05
s = SMALL.success
escalate = (1 - s) * caught + s * false_alarm
cost = call_cost(SMALL, **task, cache=True) + escalate * call_cost(LARGE, **task, cache=True)
success = s * (1 - false_alarm) + escalate * LARGE.success
report("cascade small -> large", cost, success)
```

Sulla carta la cascata pareggia il modello grande a un terzo del costo. Regge su due ipotesi: che il controllo intercetti gli errori e che il modello grande riesca proprio dove il piccolo fallisce, mentre i casi difficili spesso lo sono per entrambi. Prova ad abbassare `caught` a 0,5: la qualità scende e il costo sembra ancora migliore.

Eseguilo: `python learn.py run 13`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
large                            42.50 per 1k tasks   success 96.0%   per 1k successes   44.27
large + cache                    15.50 per 1k tasks   success 96.0%   per 1k successes   16.15
small + cache                     1.55 per 1k tasks   success 80.0%   per 1k successes    1.94
cascade small -> large            4.96 per 1k tasks   success 97.1%   per 1k successes    5.11
```

## In produzione

Imposta limiti di spesa per utente e per funzione, non solo globali. Etichetta ogni chiamata con la funzione che l'ha generata, altrimenti la bolletta è un numero senza spiegazione. Guarda il 95° percentile della latenza e non la media: è lì che stanno gli utenti che se ne vanno.

## Dove si rompe

- **Tentativi a catena.** Tre livelli di codice che riprovano tre volte ciascuno fanno 27 chiamate per un guasto.
- **Cache semantica troppo larga.** Restituire a un utente la risposta di un altro perché la domanda "somiglia" è un incidente di privacy.
- **Ottimizzare il prezzo senza misurare la qualità.** Il risparmio torna indietro come lavoro del supporto.

## Esercizio: Il prezzo di una risposta corretta

Il prezzo per token è l'unità sbagliata. Un modello economico che sbaglia metà delle volte ti fa pagare i nuovi tentativi e le persone che rimediano. Calcola il costo di un caso **risolto**, poi scopri quando conviene una cascata.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 13
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Inserisci nel simulatore i numeri di un caso reale: token misurati, prezzi veri, tasso di successo dalla tua valutazione. **È fatto quando** proponi una strategia con costo mensile stimato e indichi il valore soglia oltre il quale cambieresti idea.

## Controlla di aver capito

**1. La metrica di costo più utile per il prodotto è…**

- **A.** il prezzo per milione di token
- **B.** il costo per compito riuscito
- **C.** il numero di chiamate

<details>
<summary>Risposta</summary>

**B.** Un modello economico che richiede tre tentativi può costare più di uno caro che riesce al primo.

</details>

**2. Cosa riduce di più il tempo al primo token con un prompt lungo e fisso?**

- **A.** La cache del prefisso
- **B.** Una risposta più corta
- **C.** Una temperatura più bassa

<details>
<summary>Risposta</summary>

**A.** Il tempo al primo token dipende soprattutto dall'elaborazione dell'ingresso.

</details>

## Per approfondire

- [FrugalGPT](https://arxiv.org/abs/2305.05176)
- [RouteLLM: Learning to Route LLMs with Preference Data](https://arxiv.org/abs/2406.18665)

---

[← 12. Progettare il contesto](../12-context-engineering/README.it.md) &nbsp;·&nbsp; [14. Spezzare i documenti senza spezzare il senso →](../../04-giving-the-model-knowledge/14-chunking/README.it.md)
