[AI Engineer from scratch](../../../README.it.md) / [Governare il modello](../README.it.md)

# Output strutturati che non si rompono

Schema, validazione e riparazione: dal testo libero a dati di cui fidarsi.

[English](README.md) · Italiano &nbsp;|&nbsp; 65 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/03-steering-the-model/11-structured-outputs/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/structured-outputs)

## Perché ti serve

Appena l'uscita di un modello finisce in un database o in un'altra funzione, "quasi sempre JSON valido" non basta. Servono due garanzie separate: che la forma sia giusta e che il contenuto abbia senso.

## Come funziona

- **Forma.** Molte API accettano uno schema e vincolano la generazione: a ogni passo i token che violerebbero lo schema vengono esclusi. Il risultato è valido per costruzione.
- **Significato.** Regole che lo schema non sa esprimere: le righe sommano al totale, la scadenza viene dopo l'emissione, il codice esiste nel tuo catalogo.
- **Riparazione.** Se una regola fallisce, rimanda al modello l'errore preciso. Un tentativo o due, poi il caso passa a una persona.

L'ordine dei campi conta: il modello scrive da sinistra a destra. Mettere le evidenze prima della conclusione lo costringe a cercarle prima di decidere.

## Costruiscilo

Estrazione di una fattura con schema, regola aritmetica e ciclo di riparazione. Le risposte del modello sono simulate, compreso un errore realistico al primo giro.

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

La prima risposta era JSON perfetto. A fermarla è stata la regola sul totale, che ha fatto emergere una riga dimenticata.

Eseguilo: `python learn.py run 11`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
attempt 1 rejected: Value error, lines add up to 80.00, total says 100.00
accepted after 2 attempts: ['Hosting', 'Support'] 100.00
```

## In produzione

Misura la **percentuale di riparazioni**: se sale, qualcosa è cambiato nei documenti o nel modello. Usa la modalità strutturata nativa del fornitore quando esiste, ma non togliere la validazione. Per gli importi usa stringhe e `Decimal`, mai float.

## Dove si rompe

- **Risposta troncata.** Al limite di token il JSON finisce a metà. Controlla il motivo di arresto prima di fare il parsing.
- **Enum senza "altro".** Il modello è costretto a scegliere una categoria sbagliata.
- **Riparazioni infinite.** Senza un tetto, un documento illeggibile diventa una fattura salata.

## Esercizio: Dal testo disordinato ai dati validati

Non tutti i modelli supportano l'output vincolato. Estrai l'oggetto JSON da una risposta chiacchierona, senza farti ingannare dalle graffe dentro le stringhe, poi scrivi il ciclo che rimanda al modello l'**errore** invece di riprovare alla cieca.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 11
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Costruisci un estrattore per un tipo di documento che ricevi davvero, con almeno tre regole di significato. **È fatto quando** su 20 documenti hai zero errori non segnalati: ogni risultato è corretto oppure finisce in revisione.

## Controlla di aver capito

**1. La decodifica vincolata da uno schema garantisce…**

- **A.** che i valori siano corretti
- **B.** che la forma sia valida
- **C.** entrambe le cose

<details>
<summary>Risposta</summary>

**B.** Un totale sbagliato in un JSON perfetto resta sbagliato: serve validare il significato.

</details>

**2. Un campo può mancare nel documento. Come lo modelli?**

- **A.** Obbligatorio, così il modello si impegna
- **B.** Lo ometti dallo schema
- **C.** Annullabile, con istruzione esplicita di usare null

<details>
<summary>Risposta</summary>

**C.** Un campo obbligatorio senza via d'uscita spinge il modello a inventare.

</details>

## Per approfondire

- [Pydantic documentation](https://docs.pydantic.dev/latest/)
- [JSON Schema: Getting started](https://json-schema.org/learn/getting-started-step-by-step)

---

[← 10. Il prompt come contratto](../10-prompt-contracts/README.it.md) &nbsp;·&nbsp; [12. Progettare il contesto →](../12-context-engineering/README.it.md)
