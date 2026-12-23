"""Structured outputs that do not break

Schema, validation and repair: from free text to data you can trust.
https://futureintelligence.space/academy/paths/ai-engineer/structured-outputs
"""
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
