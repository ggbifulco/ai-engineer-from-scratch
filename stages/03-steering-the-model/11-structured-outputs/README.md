[AI Engineer from scratch](../../../README.md) / [Steering the model](../README.md)

# Structured outputs that do not break

Schema, validation and repair: from free text to data you can trust.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 65 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/03-steering-the-model/11-structured-outputs/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ai-engineer/structured-outputs)

## Why you need it

As soon as a model's output goes into a database or another function, "almost always valid JSON" is not enough. You need two separate guarantees: that the shape is right and that the content makes sense.

## How it works

- **Shape.** Many APIs accept a schema and constrain generation: at each step tokens that would violate it are excluded. The result is valid by construction.
- **Meaning.** Rules a schema cannot express: line items add up to the total, the due date follows the issue date, the code exists in your catalogue.
- **Repair.** When a rule fails, send the exact error back to the model. One or two attempts, then the case goes to a person.

Field order matters: the model writes left to right. Putting evidence before the conclusion forces it to look before deciding.

## Build it

Invoice extraction with a schema, an arithmetic rule and a repair loop. Model replies are simulated, including a realistic mistake on the first round.

```python
import json
from datetime import date
from decimal import Decimal
from pydantic import BaseModel, Field, ValidationError, model_validator

class Line(BaseModel):
    description: str
    amount: Decimal = Field(ge=0)

class Invoice(BaseModel):
    lines: list[Line] = Field(min_length=1)
    total: Decimal
    issued: date
    vat_id: str | None = Field(description="null when not printed on the document")

    @model_validator(mode="after")
    def total_matches(self):
        s = sum(l.amount for l in self.lines)
        if abs(s - self.total) > Decimal("0.01"):
            raise ValueError(f"lines add up to {s}, total says {self.total}")
        return self

def extract(document, call_model, attempts=2):
    messages = [{"role": "user", "content":
                 f"Extract the invoice as JSON.\nSchema: {json.dumps(Invoice.model_json_schema())}\n"
                 f"<document>{document}</document>"}]
    for n in range(1, attempts + 1):
        raw = call_model(messages)
        try:
            return Invoice.model_validate_json(raw), n
        except ValidationError as e:
            problems = "; ".join(err["msg"] for err in e.errors())
            print(f"attempt {n} rejected: {problems}")
            messages += [{"role": "assistant", "content": raw},
                         {"role": "user", "content": f"Fix only this: {problems}. Re-read the document."}]
    raise RuntimeError("send to human review")

replies = iter([
  '{"lines":[{"description":"Hosting","amount":"80.00"}],"total":"100.00","issued":"2026-03-02","vat_id":null}',
  '{"lines":[{"description":"Hosting","amount":"80.00"},{"description":"Support","amount":"20.00"}],'
  '"total":"100.00","issued":"2026-03-02","vat_id":null}'])
invoice, tries = extract("Hosting 80.00 / Support 20.00 / Total 100.00 / 2 March 2026", lambda m: next(replies))
print("accepted after", tries, "attempts:", [l.description for l in invoice.lines], invoice.total)
```

The first reply was perfect JSON. What stopped it was the rule on the total, which exposed a forgotten line.

Run it: `python learn.py run 11`. On a laptop CPU it prints (times will differ):

```text
attempt 1 rejected: Value error, lines add up to 80.00, total says 100.00
accepted after 2 attempts: ['Hosting', 'Support'] 100.00
```

## In production

Track the **repair rate**: when it climbs, something changed in the documents or the model. Use your provider's native structured mode where available, but keep validation. For money use strings and `Decimal`, never floats.

## Where it breaks

- **Truncated reply.** At the token limit JSON ends halfway. Check the stop reason before parsing.
- **Enums without "other".** The model is forced into a wrong category.
- **Endless repairs.** Without a cap, one unreadable document becomes an expensive bill.

## Exercise: From messy text to validated data

Not every model supports constrained output. Extract the JSON object from a chatty answer, without being fooled by braces inside strings, then write the retry loop that sends the **error** back to the model instead of asking again blindly.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 11
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Build an extractor for a document type you actually receive, with at least three meaning rules. **Done when** over 20 documents you have zero unflagged errors: each result is either correct or sent to review.

## Check your understanding

**1. Schema-constrained decoding guarantees…**

- **A.** that values are correct
- **B.** that the shape is valid
- **C.** both

<details>
<summary>Answer</summary>

**B.** A wrong total inside perfect JSON is still wrong: you must validate meaning.

</details>

**2. A field may be missing from the document. How do you model it?**

- **A.** Required, so the model tries harder
- **B.** Leave it out of the schema
- **C.** Nullable, with an explicit instruction to use null

<details>
<summary>Answer</summary>

**C.** A required field with no way out pushes the model to invent.

</details>

## Go deeper

- [Pydantic documentation](https://docs.pydantic.dev/latest/)
- [JSON Schema: Getting started](https://json-schema.org/learn/getting-started-step-by-step)

---

[← 10. The prompt as a contract](../10-prompt-contracts/README.md) &nbsp;·&nbsp; [12. Engineering the context →](../12-context-engineering/README.md)
