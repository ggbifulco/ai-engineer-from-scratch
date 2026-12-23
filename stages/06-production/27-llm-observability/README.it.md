[AI Engineer from scratch](../../../README.it.md) / [In produzione](../README.it.md)

# Monitorare un sistema LLM in produzione

Trace, segnali di qualità e alert: sapere cosa è successo e perché.

[English](README.md) · Italiano &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/06-production/27-llm-observability/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/llm-observability)

## A cosa serve

Il monitoraggio tradizionale ti dice se il servizio risponde. Ma un sistema LLM può rispondere sempre, in fretta, e dire sciocchezze. Servono quindi due punti di vista insieme: quello tecnico (tempi, errori, costi) e quello dell'utente (la risposta era giusta? gli è servita?).

## Come funziona

L'unità di base è la **trace**: un albero di operazioni, ognuna con inizio, durata e attributi. Una domanda diventa ricerca, reranking, chiamata al modello, verifica. In ogni nodo registri le versioni di prompt, modello e indice, così puoi rispondere alla domanda "che cosa è cambiato martedì?".

A partire dalle trace si ricavano tre tipi di segnali: **operativi** (latenza, errori, token, costi), **di comportamento** (astensioni, correzioni, passi per task) e **di qualità** (giudizi su un campione, reazioni degli utenti). Quelli di comportamento sono i più sottovalutati: non costano niente e spesso sono i primi a muoversi.

## Scriviamo il codice

Scriviamo un tracer minimale con contesti annidati e dati personali mascherati, più un alert che confronta i valori di oggi con quelli abituali.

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

Per eseguirlo: `python learn.py run 27`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
answer 31.0ms {'question': 'I am <email>, where is my refund?', 'prompt_version': 'v12'}
  retrieve 10.6ms {'index': '2026-05-01', 'hits': 4}
  generate 20.3ms {'model': 'model-x', 'tokens_in': 1800, 'tokens_out': 120, 'stop': 'end'}
abstention rate: today 19%, usual 6% -> ALERT (z=12.9)
repair rate: today 4%, usual 3% -> ok (z=1.7)
```

## In produzione

Usa OpenTelemetry con le convenzioni per la GenAI, così potrai cambiare strumento di visualizzazione senza riscrivere il codice. Maschera i dati personali **prima** di salvarli, imposta una scadenza e limita chi può leggere le trace. Fai valutare da un giudice l'1-5% del traffico, dando la precedenza ai casi con segnali anomali. Ogni alert deve dire cosa fare, compreso come fare il rollback.

## Errori tipici

- **Contare solo i pollici in giù.** A votare sono pochissimi utenti. Guarda anche le domande riformulate e i passaggi a un operatore.
- **Il provider aggiorna il modello.** Se usi un alias generico, il comportamento può cambiare senza che tu abbia rilasciato nulla. Fissa la versione.
- **Trace senza scadenza.** Finiscono per diventare il più grande archivio di dati personali dell'azienda.

## Esercizio: Trovare i colli di bottiglia senza esporre dati personali

Una trace è utile se ti fa capire qual è il problema e se puoi condividerla. Calcola il tempo che ogni span spende **per conto suo**, trova la catena più lenta e maschera i dati personali. Per i numeri di carta usa la formula di Luhn, così i numeri d'ordine restano leggibili.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 27
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Aggiungi OpenTelemetry al tuo agente o al tuo RAG e collega un visualizzatore open source. **Hai finito quando** una persona che non conosce il progetto, partendo solo dalla segnalazione di un utente, trova la causa in dieci minuti.

## Mettiti alla prova

**1. Un utente segnala una risposta sbagliata di ieri. Cosa ti serve per capire cosa è successo?**

- **A.** La latenza media
- **B.** Il numero di richieste
- **C.** La trace con il contesto, le versioni e le tool call

<details>
<summary>Risposta</summary>

**C.** Senza l'input esatto non puoi riprodurre il problema.

</details>

**2. Latenza ed errori sono nella norma, ma la qualità è scesa. Quale segnale te lo fa capire?**

- **A.** La valutazione di un campione del traffico
- **B.** L'uso della CPU
- **C.** I codici HTTP

<details>
<summary>Risposta</summary>

**A.** Una risposta sbagliata è comunque un 200 OK, magari velocissimo.

</details>

## Per approfondire

- [OpenTelemetry: Semantic conventions for generative AI](https://opentelemetry.io/docs/specs/semconv/gen-ai/)
- [Google SRE Book: Monitoring Distributed Systems](https://sre.google/sre-book/monitoring-distributed-systems/)

---

[← 26. Servire un LLM open](../26-llm-serving/README.it.md) &nbsp;·&nbsp; [Torna al corso →](../../../README.it.md)
