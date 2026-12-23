[AI Engineer from scratch](../../../README.it.md) / [Lavorare con gli LLM](../README.it.md)

# Costi e latenza degli LLM

Token, caching, routing e batch: come spendere meno senza perdere qualità.

[English](README.md) · Italiano &nbsp;|&nbsp; 55 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/03-steering-the-model/13-llm-cost-latency/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/llm-cost-latency)

## A cosa serve

Un prototipo da 5 euro al giorno diventa una voce di bilancio non appena arrivano gli utenti. Il costo non è un problema da rimandare, perché dipende da scelte di architettura che più avanti sarà difficile cambiare. La buona notizia è che per calcolarlo basta un po' di aritmetica.

## Come funziona

Il costo è `token_in × prezzo_in + token_out × prezzo_out`, e di solito i token in output costano molto di più. La latenza è fatta di due parti: il **time to first token**, che dipende dall'input, e il **tempo per token**, che dipende dall'output.

Ecco come puoi intervenire, partendo dalla soluzione più semplice:

1. **Tagliare** il contesto inutile e accorciare le risposte.
2. **Prompt caching** per istruzioni e documenti che si ripetono.
3. **Routing**: un modello piccolo per la maggior parte delle richieste, quello grande solo quando serve.
4. **Batch API**, spesso scontata, per tutto quello che può aspettare.
5. **Streaming**: il costo non cambia, ma l'attesa sembra più breve.

## Scriviamo il codice

Scriviamo un simulatore per confrontare le strategie prima di mettere mano al codice. I prezzi sono inventati: sostituiscili con quelli del tuo provider.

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

Sulla carta, passare prima dal modello piccolo e poi, se serve, da quello grande dà la stessa qualità a un terzo del costo. Ma il risultato si basa su due ipotesi: che il controllo intercetti gli errori e che il modello grande riesca proprio dove il piccolo fallisce, mentre spesso i casi difficili lo sono per entrambi. Prova ad abbassare `caught` a 0,5: la qualità scende e il costo sembra ancora più conveniente.

Per eseguirlo: `python learn.py run 13`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
large                            42.50 per 1k tasks   success 96.0%   per 1k successes   44.27
large + cache                    15.50 per 1k tasks   success 96.0%   per 1k successes   16.15
small + cache                     1.55 per 1k tasks   success 80.0%   per 1k successes    1.94
cascade small -> large            4.96 per 1k tasks   success 97.1%   per 1k successes    5.11
```

## In produzione

Imposta limiti di spesa per utente e per funzionalità, non soltanto globali. Associa a ogni chiamata un'etichetta con la funzionalità che l'ha generata, altrimenti la bolletta sarà un numero che nessuno sa spiegare. Per la latenza guarda il 95° percentile e non la media: è lì che si trovano gli utenti che se ne vanno.

## Errori tipici

- **Retry a catena.** Tre livelli di codice che riprovano tre volte ciascuno fanno 27 chiamate per un solo guasto.
- **Semantic cache troppo permissiva.** Se dai a un utente la risposta di un altro perché le domande si somigliano, hai un problema di privacy.
- **Tagliare i costi senza misurare la qualità.** Quello che risparmi lo ritrovi come lavoro in più per il supporto.

## Esercizio: Quanto costa una risposta corretta

Ragionare sul prezzo per token è fuorviante. Se un modello economico sbaglia metà delle volte, paghi anche i nuovi tentativi e le persone che devono rimediare. Calcola il costo di un caso **risolto**, poi scopri quando conviene provare prima il modello economico e passare a quello più costoso solo se serve.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 13
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Inserisci nel simulatore i numeri di un caso reale: token misurati, prezzi veri e success rate ricavato dalle tue valutazioni. **Hai finito quando** proponi una strategia con il costo mensile stimato e sai indicare oltre quale valore cambieresti idea.

## Mettiti alla prova

**1. Qual è la metrica di costo più utile per un prodotto?**

- **A.** Il prezzo per milione di token
- **B.** Il costo per ogni task completato con successo
- **C.** Il numero di chiamate

<details>
<summary>Risposta</summary>

**B.** Un modello economico che ha bisogno di tre tentativi può costare più di uno caro che ci riesce al primo.

</details>

**2. Hai un prompt lungo e sempre uguale. Cosa riduce di più il time to first token?**

- **A.** Il prompt caching
- **B.** Una risposta più corta
- **C.** Una temperatura più bassa

<details>
<summary>Risposta</summary>

**A.** Il time to first token dipende soprattutto dall'elaborazione dell'input.

</details>

## Per approfondire

- [FrugalGPT](https://arxiv.org/abs/2305.05176)
- [RouteLLM: Learning to Route LLMs with Preference Data](https://arxiv.org/abs/2406.18665)

---

[← 12. Context engineering: cosa dare al modello](../12-context-engineering/README.it.md) &nbsp;·&nbsp; [14. Chunking: dividere i documenti senza perdere il senso →](../../04-giving-the-model-knowledge/14-chunking/README.it.md)
