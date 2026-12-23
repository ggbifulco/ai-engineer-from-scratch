[AI Engineer from scratch](../../../README.it.md) / [Agenti AI](../README.it.md)

# Progettare i tool per un agente

Nomi, schemi ed errori: l'interfaccia di un utente che non può chiederti spiegazioni.

[English](README.md) · Italiano &nbsp;|&nbsp; 55 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/05-agents-that-act/19-tool-design/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/tool-design)

## A cosa serve

Il modello di un tool conosce soltanto la descrizione: non può aprire il codice, né chiedere a un collega. Per questo riscrivere due righe di descrizione spesso migliora un agente più del passaggio a un modello superiore.

## Come funziona

- **Nome**: un verbo e un oggetto. `search_orders`, non `orders_v2_handler`.
- **Descrizione**: cosa fa il tool, quando usarlo e quando **non** usarlo.
- **Parametri**: tipi precisi, enum al posto delle stringhe libere, un esempio per i formati. Se lo schema non permette valori sbagliati, il modello non potrà inviarli.
- **Risultato**: solo i campi utili per decidere il passo successivo. Duecento righe di JSON consumano contesto e nascondono la risposta.
- **Errore**: cosa è successo e come rimediare.
- **Permessi**: le letture sono libere, le scritture vanno dichiarate, le cancellazioni confermate.

## Scriviamo il codice

Scriviamo un registry che ricava lo schema dalla firma della funzione Python, valida gli argomenti, limita l'output e chiede conferma quando serve.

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

Per eseguirlo: `python learn.py run 19`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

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

Tratta i tool come un prodotto: raccogli le chiamate fallite, raggruppale per causa e correggi descrizioni o schemi. Se il modello sbaglia sempre lo stesso parametro, il problema è il parametro. Esegui i tool con le credenziali **dell'utente**, non con un account condiviso che può fare tutto.

## Errori tipici

- **Tool che si sovrappongono.** Se `find_user` e `search_customers` fanno quasi la stessa cosa, il modello userà un po' l'uno e un po' l'altro.
- **Zero risultati trattati come un errore.** "Nessun ordine aperto" è una risposta valida e come tale va restituita.
- **Un tool `run_sql` senza limiti.** Comodissimo nella demo, un disastro annunciato in produzione. Come minimo servono la sola lettura, un timeout e un elenco di tabelle consentite.

## Esercizio: Da una funzione Python allo schema di un tool

I framework leggono la firma di una funzione e ne ricavano la descrizione del tool. Fallo tu, poi valida gli argomenti con errori che il modello possa sfruttare: "manca city" è utile, "input non valido" no.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 19
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Prendi un'API pubblica e progetta quattro tool pensati per dei task reali. **Hai finito quando** un modello sceglie il tool giusto in 27 richieste su 30, comprese cinque in cui non deve usarne nessuno.

## Mettiti alla prova

**1. Hai un'API con 60 endpoint. Quanti tool esponi?**

- **A.** 60, uno per endpoint
- **B.** Pochi, pensati in base ai task da svolgere
- **C.** Uno solo che accetta qualsiasi URL

<details>
<summary>Risposta</summary>

**B.** Il modello ragiona per obiettivi: con un tool per ogni task si riducono i passi e gli errori.

</details>

**2. Qual è il messaggio di errore migliore?**

- **A.** 400 Bad Request
- **B.** Lo stack trace completo
- **C.** date must be YYYY-MM-DD, got '3 May'

<details>
<summary>Risposta</summary>

**C.** Dice cosa è arrivato e cosa ci si aspettava, quindi fa capire come correggere.

</details>

## Per approfondire

- [Anthropic: Writing effective tools for agents](https://www.anthropic.com/engineering/writing-tools-for-agents)
- [Toolformer](https://arxiv.org/abs/2302.04761)

---

[← 18. Come funziona un agente](../18-agent-loop/README.it.md) &nbsp;·&nbsp; [20. Scrivere un server MCP a partire dal protocollo →](../20-mcp-server/README.it.md)
