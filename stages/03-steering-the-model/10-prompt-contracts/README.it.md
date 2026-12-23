[AI Engineer from scratch](../../../README.it.md) / [Lavorare con gli LLM](../README.it.md)

# Il prompt come un contratto

Requisiti, esempi e casi limite: come scrivere istruzioni che si possono testare.

[English](README.md) · Italiano &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/03-steering-the-model/10-prompt-contracts/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/prompt-contracts)

## A cosa serve

Un prompt messo a punto per tentativi funziona sull'esempio che avevi davanti. Poi in produzione arrivano ticket vuoti, scritti in tre lingue o con due richieste nello stesso messaggio. Trattare il prompt come un contratto vuol dire mettere nero su bianco cosa entra, cosa esce e cosa fare quando succede qualcosa di imprevisto.

## Come funziona

Un buon contratto è fatto di cinque parti:

1. **Scopo**: chi userà il risultato e per decidere cosa.
2. **Definizioni**: per ogni etichetta un criterio, non soltanto un nome.
3. **Casi limite**: cosa fare se mancano i dati, se ci sono due risposte possibili o se la domanda è fuori tema.
4. **Formato**: la struttura esatta dell'output.
5. **Esempi**: pochi, scelti tra i casi più dubbi.

I dati dell'utente vanno separati dalle istruzioni con delimitatori chiari. Spiega sempre anche il **perché** di una regola, così il modello riesce ad applicarla ai casi che non hai previsto: "rispondi in due frasi, il testo verrà letto al telefono" funziona meglio di "SII BREVE".

## Scriviamo il codice

Prepariamo un piccolo banco di prova con il contratto, i casi e il confronto tra due versioni. Qui `call_model` è una funzione locale che simula il modello, così il codice gira ovunque: sostituiscila con la chiamata al tuo provider.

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

Per eseguirlo: `python learn.py run 10`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
v1: 40%
   ticket='<empty>' wanted=other got='I need more details.'
   ticket='Do you have a student plan?' wanted=other got='I need more details.'
   ticket='App crashes when I open my invoice' wanted=bug got='billing'
v2: 100%
```

## In produzione

Tieni i prompt nel repository, versionati e con i loro casi di test, e rilancia i casi a ogni modifica come faresti con qualsiasi altro test. Per ogni risposta salva nei log la versione del prompt che l'ha generata. Quando aggiorni il modello rifai tutte le prove: spesso le istruzioni aggiunte per aggirare i difetti di quello vecchio peggiorano quello nuovo, quindi prova anche a toglierle.

## Errori tipici

- **Istruzioni in conflitto.** Se nello stesso prompt scrivi "sii esaustivo" e "massimo due frasi", il risultato dipende dal caso.
- **Solo divieti.** "Non essere formale" lascia aperte mille possibilità. Descrivi il risultato che vuoi.
- **Esempi tutti uguali.** Se quattro esempi su cinque hanno la stessa etichetta, il modello tenderà a dare sempre quella.

## Esercizio: Template che segnalano gli errori

Basta una variabile mancante, o un testo dell'utente che chiude il tuo tag `</document>`, per cambiare quello che chiedi al modello senza che nessuno se ne accorga. Scrivi un renderer che in questi casi dia un errore chiaro e un confronto che elenchi le regressioni anche quando la media migliora.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 10
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Prendi un prompt che usi davvero, raccogli 25 casi reali, di cui 8 difficili, e riscrivilo sotto forma di contratto. **Hai finito quando** la nuova versione ottiene un punteggio migliore e sai dire quale riga ha risolto quale errore.

## Mettiti alla prova

**1. Qual è il modo più affidabile per migliorare un prompt?**

- **A.** Misurarlo su un insieme fisso di casi
- **B.** Renderlo più lungo
- **C.** Scrivere le istruzioni in maiuscolo

<details>
<summary>Risposta</summary>

**A.** Se non misuri, ogni modifica sistema il caso che hai davanti e ne rompe altri senza che tu te ne accorga.

</details>

**2. Quali esempi conviene inserire?**

- **A.** I più facili
- **B.** Quelli al confine tra una decisione e l'altra
- **C.** Il maggior numero possibile

<details>
<summary>Risposta</summary>

**B.** Gli esempi facili non aggiungono informazioni, quelli di confine fanno capire la regola.

</details>

## Per approfondire

- [Anthropic: Prompt engineering overview](https://docs.claude.com/en/docs/build-with-claude/prompt-engineering/overview)
- [Chain-of-Thought Prompting Elicits Reasoning in LLMs](https://arxiv.org/abs/2201.11903)

---

[← 9. Dalle probabilità al testo: sampling e decoding](../../02-inside-an-llm/09-sampling-decoding/README.it.md) &nbsp;·&nbsp; [11. Output strutturati affidabili →](../11-structured-outputs/README.it.md)
