[AI Engineer from scratch](../../../README.it.md) / [Agenti che agiscono](../README.it.md)

# Progettare strumenti per un modello

Nomi, schemi ed errori: l'interfaccia utente di chi non può chiedere aiuto.

[English](README.md) · Italiano &nbsp;|&nbsp; 55 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/05-agents-that-act/19-tool-design/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/tool-design)

## Perché ti serve

Per il modello la descrizione di uno strumento è tutto ciò che esiste. Non può aprire il codice né chiedere a un collega. Spesso riscrivere due righe di descrizione migliora un agente più che passare a un modello superiore.

## Come funziona

- **Nome**: verbo e oggetto. `search_orders`, non `orders_v2_handler`.
- **Descrizione**: cosa fa, quando usarlo, quando **non** usarlo.
- **Parametri**: tipi stretti, enum al posto di stringhe libere, un esempio per i formati. Se uno stato non valido non è esprimibile, non accadrà.
- **Risultato**: solo i campi utili alla decisione successiva. Duecento righe di JSON consumano contesto e nascondono la risposta.
- **Errore**: cosa è successo e come rimediare.
- **Permessi**: letture libere, scritture dichiarate, distruzioni confermate.

## Costruiscilo

Un registro che ricava lo schema dalla firma Python, valida gli argomenti, limita l'output e chiede conferma quando serve.

```python
import inspect, json
from typing import Annotated, Literal, get_type_hints
from pydantic import Field, ValidationError, create_model

class Registry:
    def __init__(self): self.tools = {}

    def tool(self, effect: Literal["read", "write", "destroy"] = "read"):
        def wrap(fn):
            hints = get_type_hints(fn, include_extras=True)
            fields = {n: (hints[n], ... if p.default is p.empty else p.default)
                      for n, p in inspect.signature(fn).parameters.items()}
            self.tools[fn.__name__] = (fn, create_model(fn.__name__, **fields), effect)
            return fn
        return wrap

    def specs(self):
        return [{"name": n, "description": inspect.getdoc(fn), "input_schema": m.model_json_schema()}
                for n, (fn, m, _) in self.tools.items()]

    def call(self, name, args, confirm=lambda n, a: False, limit=400):
        fn, model, effect = self.tools[name]
        try: clean = model(**args)
        except ValidationError as e:
            return "ERROR " + "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']} (got {x['input']!r})" for x in e.errors())
        if effect == "destroy" and not confirm(name, args): return "DENIED: a person must approve this action"
        out = json.dumps(fn(**clean.model_dump()))
        return out if len(out) <= limit else out[:limit] + f"... truncated, {len(out)} chars. Narrow the filters."

reg = Registry()

@reg.tool()
def search_orders(status: Literal["open", "shipped", "delivered"],
                  limit: Annotated[int, Field(ge=1, le=20, description="how many to return")] = 5):
    """Find orders by status. Use it when the customer has no order id. Not for refunds."""
    return [{"id": 8800 + i, "status": status} for i in range(limit)]

@reg.tool(effect="destroy")
def cancel_order(order_id: Annotated[int, Field(description="numeric id, e.g. 8812")]):
    """Cancel an order for good. Only for orders with status 'open'."""
    return {"cancelled": order_id}

print(json.dumps(reg.specs()[0], indent=1)[:420], "...\n")
print(reg.call("search_orders", {"status": "sent"}))
print(reg.call("search_orders", {"status": "open", "limit": 2}))
print(reg.call("cancel_order", {"order_id": 8812}))
print(reg.call("cancel_order", {"order_id": 8812}, confirm=lambda n, a: True))
```

Eseguilo: `python learn.py run 19`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
{
 "name": "search_orders",
 "description": "Find orders by status. Use it when the customer has no order id. Not for refunds.",
 "input_schema": {
  "properties": {
   "status": {
    "enum": [
     "open",
     "shipped",
     "delivered"
    ],
    "title": "Status",
    "type": "string"
   },
   "limit": {
    "default": 5,
    "description": "how many to return",
    "maximum": 20,
    "minimum": 1,
    "title": ...

ERROR status: Input should be 'open', 'shipped' or 'delivered' (got 'sent')
[{"id": 8800, "status": "open"}, {"id": 8801, "status": "open"}]
DENIED: a person must approve this action
{"cancelled": 8812}
```

## In produzione

Tratta gli strumenti come un prodotto: raccogli le chiamate fallite, raggruppale per causa e correggi descrizioni o schemi. Se il modello sbaglia sempre lo stesso parametro, il problema è il parametro. Esegui gli strumenti con le credenziali **dell'utente**, non con un account onnipotente condiviso.

## Dove si rompe

- **Strumenti sovrapposti.** `find_user` e `search_customers` fanno quasi la stessa cosa e il modello alterna.
- **Zero risultati presentati come errore.** "Nessun ordine aperto" è una risposta valida e va detta così.
- **Uno strumento `run_sql` senza limiti.** Comodo nella demo, incidente in produzione. Almeno sola lettura, timeout e tabelle consentite.

## Esercizio: Da una funzione Python a uno schema

I framework trasformano le funzioni in descrizioni di strumenti leggendone la firma. Fallo tu, poi valida gli argomenti con errori che un modello possa usare: "manca city" aiuta, "input non valido" no.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 19
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Prendi un'API pubblica e progetta quattro strumenti attorno a compiti reali. **È fatto quando** un modello sceglie lo strumento giusto in 27 richieste su 30, comprese cinque per cui non deve usarne nessuno.

## Controlla di aver capito

**1. Hai un'API con 60 endpoint. Quanti strumenti esponi?**

- **A.** 60, uno per endpoint
- **B.** Pochi, costruiti attorno ai compiti
- **C.** Uno solo che accetta qualsiasi URL

<details>
<summary>Risposta</summary>

**B.** Il modello ragiona per obiettivi. Uno strumento per compito riduce passi ed errori.

</details>

**2. Il messaggio d'errore migliore è…**

- **A.** 400 Bad Request
- **B.** lo stack trace completo
- **C.** date must be YYYY-MM-DD, got '3 May'

<details>
<summary>Risposta</summary>

**C.** Dice cosa è arrivato, cosa serviva e quindi come correggere.

</details>

## Per approfondire

- [Anthropic: Writing effective tools for agents](https://www.anthropic.com/engineering/writing-tools-for-agents)
- [Toolformer](https://arxiv.org/abs/2302.04761)

---

[← 18. Il ciclo di un agente](../18-agent-loop/README.it.md) &nbsp;·&nbsp; [20. Un server MCP dal protocollo in su →](../20-mcp-server/README.it.md)
