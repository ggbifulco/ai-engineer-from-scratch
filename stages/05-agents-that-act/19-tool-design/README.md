[AI Engineer from scratch](../../../README.md) / [Agents that act](../README.md)

# Designing tools for a model

Names, schemas and errors: the user interface of someone who cannot ask for help.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 55 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/05-agents-that-act/19-tool-design/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ai-engineer/tool-design)

## Why you need it

For the model, a tool's description is all there is. It cannot open the code or ask a colleague. Rewriting two lines of description often improves an agent more than moving to a better model.

## How it works

- **Name**: verb and object. `search_orders`, not `orders_v2_handler`.
- **Description**: what it does, when to use it, when **not** to.
- **Parameters**: strict types, enums instead of free strings, an example for formats. If an invalid state cannot be expressed, it will not happen.
- **Result**: only the fields useful for the next decision. Two hundred lines of JSON burn context and hide the answer.
- **Error**: what happened and how to fix it.
- **Permissions**: free reads, declared writes, confirmed destruction.

## Build it

A registry that derives the schema from the Python signature, validates arguments, caps output and asks for confirmation when needed.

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

Run it: `python learn.py run 19`. On a laptop CPU it prints (times will differ):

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

## In production

Treat tools as a product: collect failed calls, group them by cause and fix descriptions or schemas. If the model always gets the same parameter wrong, the parameter is the problem. Run tools with the **user's** credentials, not a shared all-powerful account.

## Where it breaks

- **Overlapping tools.** `find_user` and `search_customers` do nearly the same thing and the model alternates.
- **Zero results shown as an error.** "No open orders" is a valid answer and should read like one.
- **An unrestricted `run_sql`.** Handy in the demo, an incident in production. At minimum read-only, timeouts and allowed tables.

## Exercise: From a Python function to a tool schema

Frameworks turn functions into tool descriptions by reading their signature. Do it yourself, then validate the arguments with error messages a model can act on: "missing city" helps, "invalid input" does not.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 19
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Take a public API and design four tools around real tasks. **Done when** a model picks the right tool in 27 of 30 requests, including five where it should use none.

## Check your understanding

**1. You have an API with 60 endpoints. How many tools do you expose?**

- **A.** 60, one per endpoint
- **B.** A few, built around tasks
- **C.** One that accepts any URL

<details>
<summary>Answer</summary>

**B.** The model thinks in goals. A tool per task cuts steps and mistakes.

</details>

**2. The best error message is…**

- **A.** 400 Bad Request
- **B.** the full stack trace
- **C.** date must be YYYY-MM-DD, got '3 May'

<details>
<summary>Answer</summary>

**C.** It says what arrived, what was needed, and so how to fix it.

</details>

## Go deeper

- [Anthropic: Writing effective tools for agents](https://www.anthropic.com/engineering/writing-tools-for-agents)
- [Toolformer](https://arxiv.org/abs/2302.04761)

---

[← 18. The agent loop](../18-agent-loop/README.md) &nbsp;·&nbsp; [20. An MCP server from the protocol up →](../20-mcp-server/README.md)
