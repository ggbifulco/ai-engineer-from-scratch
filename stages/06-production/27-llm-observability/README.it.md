[AI Engineer from scratch](../../../README.it.md) / [Produzione](../README.it.md)

# Osservare un sistema LLM in produzione

Tracce, segnali di qualità e allarmi: sapere cosa è successo e perché.

[English](README.md) · Italiano &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/06-production/27-llm-observability/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/llm-observability)

## Perché ti serve

Il monitoraggio classico dice se il servizio risponde. Un sistema LLM può rispondere sempre, in fretta, e dire sciocchezze. Servono due viste insieme: quella dell'ingegnere (tempi, errori, costi) e quella dell'utente (era giusto? gli è servito?).

## Come funziona

L'unità di base è la **traccia**: un albero di operazioni con inizio, durata e attributi. Una domanda diventa ricerca, riordino, chiamata al modello, verifica. Ogni nodo registra le versioni di prompt, modello e indice, così puoi rispondere a "cosa è cambiato martedì?".

Sopra le tracce stanno tre livelli di segnali: **operativi** (latenza, errori, token, costo), **di comportamento** (astensioni, riparazioni, passi per compito), **di qualità** (giudizi su un campione, reazioni degli utenti). Quelli di comportamento sono i più sottovalutati: costano zero e spesso si muovono per primi.

## Costruiscilo

Un tracer minimo con contesto annidato e oscuramento dei dati personali, più un allarme che confronta oggi con la norma.

```python
import contextvars, re, time, uuid
from contextlib import contextmanager
from statistics import mean, stdev

current = contextvars.ContextVar("span", default=None)
SPANS = []

def redact(v):
    if not isinstance(v, str): return v
    v = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "<email>", v)
    return re.sub(r"\b(?:\d[ -]?){13,16}\b", "<card>", v)

@contextmanager
def span(name, **attrs):
    parent = current.get()
    s = dict(id=uuid.uuid4().hex[:8], name=name, parent=parent and parent["id"],
             trace=parent["trace"] if parent else uuid.uuid4().hex[:8], error=None,
             attrs={k: redact(v) for k, v in attrs.items()})
    token, t0 = current.set(s), time.perf_counter()
    try: yield s["attrs"]
    except Exception as e: s["error"] = repr(e); raise
    finally:
        s["ms"] = round((time.perf_counter() - t0) * 1000, 1)
        SPANS.append(s); current.reset(token)

with span("answer", question="I am anna@mail.example, where is my refund?", prompt_version="v12"):
    with span("retrieve", index="2026-05-01") as a:
        time.sleep(0.01); a["hits"] = 4
    with span("generate", model="model-x") as a:
        time.sleep(0.02); a.update(tokens_in=1800, tokens_out=120, stop="end")

def show(parent=None, depth=0):
    for s in [s for s in SPANS if s["parent"] == parent]:
        print("  " * depth + f"{s['name']} {s['ms']}ms {s['attrs']}"); show(s["id"], depth + 1)
show()

def alert(history, today, name, z=3):
    m, sd = mean(history), stdev(history)
    score = (today - m) / sd if sd else 0
    print(f"{name}: today {today:.0%}, usual {m:.0%} -> {'ALERT' if abs(score) > z else 'ok'} (z={score:.1f})")
alert([.06, .07, .05, .06, .08, .06, .07], .19, "abstention rate")
alert([.02, .03, .02, .04, .03, .02, .03], .04, "repair rate")
```

Eseguilo: `python learn.py run 27`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
answer 31.0ms {'question': 'I am <email>, where is my refund?', 'prompt_version': 'v12'}
  retrieve 10.6ms {'index': '2026-05-01', 'hits': 4}
  generate 20.3ms {'model': 'model-x', 'tokens_in': 1800, 'tokens_out': 120, 'stop': 'end'}
abstention rate: today 19%, usual 6% -> ALERT (z=12.9)
repair rate: today 4%, usual 3% -> ok (z=1.7)
```

## In produzione

Usa OpenTelemetry con le convenzioni per l'IA generativa: potrai cambiare strumento di visualizzazione senza riscrivere il codice. Oscura i dati personali **prima** di salvarli, imposta una scadenza e limita chi può leggere le tracce. Valuta con un giudice l'1-5% del traffico, dando precedenza ai casi con segnali strani. Ogni allarme deve indicare cosa fare, compreso come tornare alla versione precedente.

## Dove si rompe

- **Contare solo i pollici in giù.** Pochissimi utenti votano. Osserva anche domande riformulate e passaggi a un operatore.
- **Il fornitore aggiorna il modello.** Se usi un alias generico, il comportamento può cambiare senza un tuo rilascio. Fissa la versione.
- **Tracce senza scadenza.** Diventano il più grande archivio di dati personali dell'azienda.

## Esercizio: Dove va il tempo, senza rivelare segreti

Una traccia serve solo se indica il colpevole ed è condivisibile. Calcola il tempo **proprio** di ogni span, trova la catena più lenta e oscura i dati personali, verificando i numeri di carta con la formula di Luhn così i numeri d'ordine restano leggibili.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 27
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Strumenta il tuo agente o RAG con OpenTelemetry e un visualizzatore open source. **È fatto quando** qualcuno che non conosce il progetto, partendo dalla sola segnalazione di un utente, trova la causa in dieci minuti.

## Controlla di aver capito

**1. Un utente segnala una risposta sbagliata di ieri. Cosa ti serve per capirla?**

- **A.** La media di latenza
- **B.** Il numero di richieste
- **C.** La traccia con contesto, versioni e chiamate agli strumenti

<details>
<summary>Risposta</summary>

**C.** Senza l'ingresso esatto il problema non è riproducibile.

</details>

**2. Latenza ed errori sono normali, ma la qualità è scesa. Quale segnale lo rivela?**

- **A.** La valutazione di un campione del traffico
- **B.** L'uso della CPU
- **C.** I codici HTTP

<details>
<summary>Risposta</summary>

**A.** Una risposta sbagliata è un 200 OK velocissimo.

</details>

## Per approfondire

- [OpenTelemetry: Semantic conventions for generative AI](https://opentelemetry.io/docs/specs/semconv/gen-ai/)
- [Google SRE Book: Monitoring Distributed Systems](https://sre.google/sre-book/monitoring-distributed-systems/)

---

[← 26. Servire un LLM open](../26-llm-serving/README.it.md) &nbsp;·&nbsp; [Torna al corso →](../../../README.it.md)
