[AI Engineer from scratch](../../../README.it.md) / [Governare il modello](../README.it.md)

# Il prompt come contratto

Specifiche, esempi e casi limite: scrivere istruzioni che si possono testare.

[English](README.md) · Italiano &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/03-steering-the-model/10-prompt-contracts/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/prompt-contracts)

## Perché ti serve

Un prompt scritto a tentativi funziona sull'esempio che avevi davanti. In produzione arrivano ticket vuoti, in tre lingue, con due richieste dentro. Trattare il prompt come un contratto significa dire cosa entra, cosa esce, e cosa succede quando la situazione non è prevista.

## Come funziona

Un buon contratto ha cinque parti:

1. **Scopo**: chi userà il risultato e per quale decisione.
2. **Definizioni**: ogni etichetta con un criterio, non solo un nome.
3. **Casi limite**: cosa fare se mancano dati, se ci sono due risposte, se la domanda è fuori ambito.
4. **Formato**: struttura esatta dell'uscita.
5. **Esempi**: pochi, scelti vicino ai confini.

I dati dell'utente vanno separati dalle istruzioni con delimitatori chiari. Spiegare il **perché** di una regola aiuta il modello a generalizzarla: "rispondi in due frasi, verrà letto al telefono" funziona meglio di "SII BREVE".

## Costruiscilo

Un piccolo banco di prova: contratto, casi e confronto tra versioni. `call_model` qui è un sostituto locale, così il codice gira ovunque. Sostituiscilo con la chiamata al tuo fornitore.

```python
from string import Template

V1 = Template("Classify this ticket as billing, bug or other: $ticket")
V2 = Template("""You route support tickets. A wrong route costs the customer a day.

Labels
- billing: money already charged, invoices, refunds
- bug: the product behaves differently from what is documented
- other: everything else, including empty or unclear messages

If two labels fit, choose the one that blocks the customer.
Reply with the label only.

<ticket>
$ticket
</ticket>""")

CASES = [("I was charged twice", "billing"), ("Export button does nothing", "bug"),
         ("", "other"), ("Do you have a student plan?", "other"),
         ("App crashes when I open my invoice", "bug")]

def call_model(prompt):
    """Offline stand-in. It only follows rules that the prompt actually states."""
    ticket = prompt.split("<ticket>")[-1].split("</ticket>")[0] if "<ticket>" in prompt else prompt.split(": ", 1)[1]
    t = ticket.lower()
    if "blocks the customer" in prompt and "crash" in t: return "bug"
    if "charge" in t or "invoice" in t: return "billing"
    if "nothing" in t or "crash" in t: return "bug"
    return "other" if "unclear" in prompt else "I need more details."

def score(template):
    failures = []
    for ticket, want in CASES:
        got = call_model(template.substitute(ticket=ticket)).strip()
        if got != want: failures.append((ticket or "<empty>", want, got))
    return 1 - len(failures) / len(CASES), failures

for name, t in {"v1": V1, "v2": V2}.items():
    acc, failures = score(t)
    print(f"{name}: {acc:.0%}")
    for f in failures: print("   ticket=%r wanted=%s got=%r" % f)
```

Eseguilo: `python learn.py run 10`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
v1: 40%
   ticket='<empty>' wanted=other got='I need more details.'
   ticket='Do you have a student plan?' wanted=other got='I need more details.'
   ticket='App crashes when I open my invoice' wanted=bug got='billing'
v2: 100%
```

## In produzione

Tieni i prompt nel repository, con versione e casi di prova accanto, e fai girare i casi a ogni modifica come fai con i test. Registra quale versione ha generato ogni risposta. Quando aggiorni il modello rilancia tutto: le istruzioni aggiunte per aggirare i difetti del modello precedente spesso peggiorano quello nuovo, quindi prova anche a toglierle.

## Dove si rompe

- **Istruzioni in conflitto.** "Sii esaustivo" e "massimo due frasi" nello stesso prompt danno risultati casuali.
- **Solo divieti.** "Non essere formale" lascia aperte mille alternative. Descrivi ciò che vuoi.
- **Esempi tutti uguali.** Se quattro esempi su cinque hanno la stessa etichetta, il modello impara la frequenza.

## Esercizio: Template che si rifiutano di mentire

Una variabile mancante, o un testo utente che chiude il tuo tag `</document>`, cambia in silenzio ciò che chiedi al modello. Scrivi un renderer che fallisca rumorosamente e un confronto che elenchi le regressioni anche quando la media migliora.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 10
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Prendi un prompt che usi davvero, raccogli 25 casi reali di cui 8 difficili, e scrivine una versione a contratto. **È fatto quando** la nuova versione migliora il punteggio e puoi indicare quale riga ha risolto quale errore.

## Controlla di aver capito

**1. Il modo più affidabile per migliorare un prompt è…**

- **A.** misurarlo su un insieme fisso di casi
- **B.** renderlo più lungo
- **C.** scrivere le istruzioni in maiuscolo

<details>
<summary>Risposta</summary>

**A.** Senza misura, ogni modifica sistema il caso che hai davanti e ne rompe altri senza che te ne accorga.

</details>

**2. Quali esempi conviene inserire?**

- **A.** Quelli più facili
- **B.** Quelli vicini ai confini tra una decisione e l'altra
- **C.** Il maggior numero possibile

<details>
<summary>Risposta</summary>

**B.** Gli esempi facili non aggiungono informazione, quelli di confine mostrano la regola.

</details>

## Per approfondire

- [Anthropic: Prompt engineering overview](https://docs.claude.com/en/docs/build-with-claude/prompt-engineering/overview)
- [Chain-of-Thought Prompting Elicits Reasoning in LLMs](https://arxiv.org/abs/2201.11903)

---

[← 9. Dalla distribuzione alla frase](../../02-inside-an-llm/09-sampling-decoding/README.it.md) &nbsp;·&nbsp; [11. Output strutturati che non si rompono →](../11-structured-outputs/README.it.md)
