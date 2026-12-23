[AI Engineer from scratch](../../../README.it.md) / [Agenti che agiscono](../README.it.md)

# Il ciclo di un agente

Osserva, decidi, agisci, fermati: un agente completo in un file.

[English](README.md) · Italiano &nbsp;|&nbsp; 75 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/05-agents-that-act/18-agent-loop/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/agent-loop)

## Perché ti serve

Sotto ogni framework per agenti c'è un ciclo `while` di poche righe. Vederlo nudo aiuta a decidere quando serve un agente e quando basta una funzione, e a capire dove si infilano costi, blocchi e comportamenti strani.

## Come funziona

A ogni giro il modello riceve la cronologia e l'elenco degli strumenti. Può rispondere, e allora il ciclo finisce, oppure chiedere di usare uno strumento. Il tuo codice lo esegue e aggiunge il risultato alla cronologia. Il modello **non esegue nulla**: propone, tu disponi.

Tre limiti rendono il ciclo sicuro: numero massimo di passi, budget di spesa, rilevamento delle ripetizioni. Ogni uscita deve avere un motivo registrato.

## Costruiscilo

Il ciclo completo. Il modello è simulato da un copione che comprende un errore da cui riprendersi e, nel secondo caso, un blocco.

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

Eseguilo: `python learn.py run 18`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
   ('get_order', {'order_id': '#8812'}, "ERROR: no order '#8812'. Ids are 4 digits, e.g. '8812'")
   ('get_order', {'order_id': '8812'}, '{"status": "delivered", "days_ago": 12}')
done -> Delivered 12 days ago, so it is within the 30-day window.
loop detected after 2 calls
```

## In produzione

Usa la chiamata a strumenti nativa del fornitore, che valida gli argomenti e supporta chiamate parallele. Salva lo stato dopo ogni passo, così un riavvio non ricomincia da capo. Per le azioni irreversibili (pagamenti, invii, cancellazioni) separa **proporre** da **confermare** e metti una persona nel mezzo.

## Dove si rompe

- **Successo dichiarato, non avvenuto.** "Ho inviato l'email" senza alcuna chiamata nel registro. Verifica l'effetto, non la frase.
- **Errori che si sommano.** Dieci passi affidabili al 95% danno un compito riuscito nel 60% dei casi. Meno passi, più controlli.
- **Azioni ripetute dopo un riavvio.** Senza chiavi di idempotenza il cliente viene rimborsato due volte.

## Esercizio: Un ciclo che sa quando fermarsi

Scrivi il cuore di un agente. Deve sopravvivere a strumenti che falliscono o non esistono, accorgersi quando il modello ripete la stessa chiamata, e dire sempre **perché** si è fermato.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 18
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Collega il ciclo a un modello vero con tre strumenti, uno dei quali fallisce a caso una volta su quattro. **È fatto quando** completa 18 compiti su 20 e ogni fallimento ha un motivo di arresto leggibile.

## Controlla di aver capito

**1. Il compito ha sempre gli stessi tre passaggi. Ti serve un agente?**

- **A.** Sì, sempre
- **B.** Solo con un modello grande
- **C.** No: una sequenza fissa è più economica e prevedibile

<details>
<summary>Risposta</summary>

**C.** Un agente serve quando il percorso non è noto in anticipo.

</details>

**2. Uno strumento solleva un'eccezione. Cosa fa il ciclo?**

- **A.** Restituisce l'errore al modello come osservazione
- **B.** Termina il programma
- **C.** Riprova in silenzio all'infinito

<details>
<summary>Risposta</summary>

**A.** Un messaggio d'errore chiaro è informazione: il modello può correggere gli argomenti.

</details>

## Per approfondire

- [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)
- [Anthropic: Building effective agents](https://www.anthropic.com/engineering/building-effective-agents)

---

[← 17. Misurare un sistema RAG](../../04-giving-the-model-knowledge/17-rag-evaluation/README.it.md) &nbsp;·&nbsp; [19. Progettare strumenti per un modello →](../19-tool-design/README.it.md)
