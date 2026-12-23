[AI Engineer from scratch](../../../README.it.md) / [Agenti AI](../README.it.md)

# Come funziona un agente

Osserva, decide, agisce e sa quando fermarsi: un agente completo in un solo file.

[English](README.md) · Italiano &nbsp;|&nbsp; 75 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/05-agents-that-act/18-agent-loop/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/agent-loop)

## A cosa serve

Sotto ogni framework per agenti c'è un ciclo `while` di poche righe. Se lo guardi senza tutto il resto intorno, capisci quando ti serve davvero un agente e quando basta una funzione, e anche da dove arrivano i costi, i blocchi e i comportamenti strani.

## Come funziona

A ogni iterazione il modello riceve la cronologia e l'elenco dei tool. Può dare la risposta finale, e allora il loop termina, oppure chiedere di usare un tool. In quel caso il tuo codice lo esegue e aggiunge il risultato alla cronologia. Il modello **non esegue niente**: si limita a proporre, chi agisce è il tuo codice.

Per rendere sicuro il loop servono tre limiti: un numero massimo di passi, un budget di spesa e un controllo sulle ripetizioni. Ogni volta che l'agente si ferma, il motivo deve finire nei log.

## Scriviamo il codice

Scriviamo il loop completo. Il modello è simulato con una sequenza di risposte già pronte: nel primo caso c'è un errore da cui riprendersi, nel secondo l'agente resta bloccato.

```python
import json
from dataclasses import dataclass, field

TOOLS = {}
def tool(fn): TOOLS[fn.__name__] = fn; return fn

@tool
def get_order(order_id: str):
    orders = {"8812": {"status": "delivered", "days_ago": 12}}
    if order_id not in orders:
        raise ValueError(f"no order {order_id!r}. Ids are 4 digits, e.g. '8812'")
    return orders[order_id]

@dataclass
class Run:
    answer: str | None = None
    stopped: str = ""
    trace: list = field(default_factory=list)

def run_agent(question, call_model, max_steps=8):
    messages, seen, run = [{"role": "user", "content": question}], {}, Run()
    for step in range(max_steps):
        move = call_model(messages, list(TOOLS))          # {"answer": ...} or {"tool":, "args":}
        if "answer" in move:
            run.answer, run.stopped = move["answer"], "done"
            return run
        key = json.dumps(move, sort_keys=True)
        seen[key] = seen.get(key, 0) + 1
        if seen[key] >= 3:                                # same call, same args, third time
            run.stopped = "loop detected"; return run
        try:
            if move["tool"] not in TOOLS: raise ValueError(f"unknown tool, available: {list(TOOLS)}")
            result = json.dumps(TOOLS[move["tool"]](**move["args"]))
        except Exception as e:                            # errors are observations, not crashes
            result = f"ERROR: {e}"
        run.trace.append((move["tool"], move["args"], result))
        messages += [{"role": "assistant", "content": key}, {"role": "tool", "content": result}]
    run.stopped = "step limit"
    return run

script = iter([{"tool": "get_order", "args": {"order_id": "#8812"}},
               {"tool": "get_order", "args": {"order_id": "8812"}},
               {"answer": "Delivered 12 days ago, so it is within the 30-day window."}])
good = run_agent("Can I return order #8812?", lambda m, t: next(script))
for t in good.trace: print("  ", t)
print(good.stopped, "->", good.answer)

stuck = run_agent("...", lambda m, t: {"tool": "get_order", "args": {"order_id": "0"}})
print(stuck.stopped, "after", len(stuck.trace), "calls")
```

Per eseguirlo: `python learn.py run 18`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
   ('get_order', {'order_id': '#8812'}, "ERROR: no order '#8812'. Ids are 4 digits, e.g. '8812'")
   ('get_order', {'order_id': '8812'}, '{"status": "delivered", "days_ago": 12}')
done -> Delivered 12 days ago, so it is within the 30-day window.
loop detected after 2 calls
```

## In produzione

Usa il tool calling nativo del provider, che valida gli argomenti e supporta le chiamate parallele. Salva lo stato dopo ogni passo, così un riavvio non ti costringe a ricominciare da capo. Per le azioni irreversibili, come pagamenti, invii e cancellazioni, tieni separate la **proposta** e la **conferma**, e in mezzo metti una persona.

## Errori tipici

- **Successo dichiarato ma mai avvenuto.** L'agente scrive "Ho inviato l'email", ma nei log non c'è nessuna chiamata. Verifica che l'azione sia avvenuta, non fidarti della frase.
- **Errori che si accumulano.** Con dieci passi affidabili al 95%, il task riesce solo nel 60% dei casi. Meno passi fai e più controlli metti, meglio è.
- **Azioni ripetute dopo un riavvio.** Senza chiavi di idempotenza, il cliente viene rimborsato due volte.

## Esercizio: Un agent loop che sa quando fermarsi

Scrivi il cuore di un agente. Deve gestire i tool che falliscono o che non esistono, accorgersi quando il modello ripete la stessa chiamata e dire sempre **perché** si è fermato.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 18
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Collega il loop a un modello vero e dagli tre tool, uno dei quali deve fallire a caso una volta su quattro. **Hai finito quando** l'agente completa 18 task su 20 e per ogni fallimento si capisce subito perché si è fermato.

## Mettiti alla prova

**1. Il task è sempre composto dagli stessi tre passaggi. Ti serve un agente?**

- **A.** Sì, sempre
- **B.** Solo se usi un modello grande
- **C.** No: una sequenza fissa costa meno ed è più prevedibile

<details>
<summary>Risposta</summary>

**C.** Un agente serve quando non sai in anticipo quali passi andranno fatti.

</details>

**2. Un tool solleva un'eccezione. Cosa deve fare il loop?**

- **A.** Restituire l'errore al modello come risultato del tool
- **B.** Terminare il programma
- **C.** Riprovare all'infinito senza dire nulla

<details>
<summary>Risposta</summary>

**A.** Un messaggio di errore chiaro è un'informazione utile: il modello può correggere gli argomenti.

</details>

## Per approfondire

- [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)
- [Anthropic: Building effective agents](https://www.anthropic.com/engineering/building-effective-agents)

---

[← 17. Valutare un sistema RAG](../../04-giving-the-model-knowledge/17-rag-evaluation/README.it.md) &nbsp;·&nbsp; [19. Progettare i tool per un agente →](../19-tool-design/README.it.md)
