"""Designing tools for a model

Names, schemas and errors: the user interface of someone who cannot ask for help.
https://futureintelligence.space/academy/paths/ai-engineer/tool-design
"""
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
