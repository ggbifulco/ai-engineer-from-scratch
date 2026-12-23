[AI Engineer from scratch](../../../README.it.md) / [Lavorare con gli LLM](../README.it.md)

# Output strutturati affidabili

Schema, validazione e correzione automatica: come ottenere dal testo libero dati di cui ti puoi fidare.

[English](README.md) · Italiano &nbsp;|&nbsp; 65 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/03-steering-the-model/11-structured-outputs/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/structured-outputs)

## A cosa serve

Quando l'output di un modello finisce in un database o in un'altra funzione, un JSON valido "quasi sempre" non basta più. Ti servono due garanzie distinte: che il formato sia corretto e che il contenuto abbia senso.

## Come funziona

- **Formato.** Molte API accettano uno schema e vincolano la generazione: a ogni passo vengono esclusi i token che lo violerebbero, quindi il risultato è valido per forza.
- **Contenuto.** Ci sono regole che uno schema non può esprimere: le righe devono sommare al totale, la scadenza deve venire dopo l'emissione, il codice deve esistere nel tuo catalogo.
- **Correzione.** Se una regola non è rispettata, rimanda al modello l'errore esatto. Dopo uno o due tentativi il caso passa a una persona.

Conta anche l'ordine dei campi, perché il modello scrive da sinistra a destra. Se metti gli elementi di prova prima della conclusione, lo costringi a cercarli prima di decidere.

## Scriviamo il codice

Estraiamo i dati di una fattura usando uno schema, una regola aritmetica e un ciclo di correzione. Le risposte del modello sono simulate e la prima contiene un errore realistico.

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

La prima risposta era un JSON perfetto. A bloccarla è stata la regola sul totale, che ha fatto emergere una riga dimenticata.

Per eseguirlo: `python learn.py run 11`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
attempt 1 rejected: Value error, lines add up to 80.00, total says 100.00
accepted after 2 attempts: ['Hosting', 'Support'] 100.00
```

## In produzione

Tieni d'occhio la **percentuale di correzioni**: se sale, è cambiato qualcosa nei documenti o nel modello. Se il tuo provider offre gli output strutturati nativi usali, ma non eliminare la validazione. Per gli importi usa stringhe e `Decimal`, mai i float.

## Errori tipici

- **Risposta troncata.** Se il modello raggiunge il limite di token, il JSON si interrompe a metà. Controlla lo stop reason prima di fare il parsing.
- **Enum senza "altro".** Se la categoria giusta non c'è, il modello è obbligato a sceglierne una sbagliata.
- **Tentativi senza limite.** Se non metti un tetto, un documento illeggibile può costarti una fortuna.

## Esercizio: Dal testo libero ai dati validati

Non tutti i modelli supportano gli output strutturati. Estrai l'oggetto JSON da una risposta piena di testo superfluo, senza farti ingannare dalle parentesi graffe dentro le stringhe. Poi scrivi un loop che rimandi al modello l'**errore**, invece di riprovare alla cieca.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 11
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Costruisci un estrattore per un tipo di documento che ricevi davvero, con almeno tre regole sul contenuto. **Hai finito quando**, su 20 documenti, nessun errore passa inosservato: ogni risultato è corretto oppure finisce in revisione.

## Mettiti alla prova

**1. Che cosa garantisce la generazione vincolata a uno schema?**

- **A.** Che i valori siano corretti
- **B.** Che il formato sia valido
- **C.** Tutte e due le cose

<details>
<summary>Risposta</summary>

**B.** Un totale sbagliato dentro un JSON perfetto resta sbagliato: bisogna validare anche il contenuto.

</details>

**2. Un campo può mancare nel documento. Come lo definisci nello schema?**

- **A.** Obbligatorio, così il modello si impegna a trovarlo
- **B.** Lo escludi dallo schema
- **C.** Nullable, con l'istruzione esplicita di usare null

<details>
<summary>Risposta</summary>

**C.** Se il campo è obbligatorio e il dato non c'è, il modello è portato a inventarselo.

</details>

## Per approfondire

- [Pydantic documentation](https://docs.pydantic.dev/latest/)
- [JSON Schema: Getting started](https://json-schema.org/learn/getting-started-step-by-step)

---

[← 10. Il prompt come un contratto](../10-prompt-contracts/README.it.md) &nbsp;·&nbsp; [12. Context engineering: cosa dare al modello →](../12-context-engineering/README.it.md)
