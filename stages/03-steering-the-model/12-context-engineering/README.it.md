[AI Engineer from scratch](../../../README.it.md) / [Governare il modello](../README.it.md)

# Progettare il contesto

Un budget finito di token: cosa mettere, in quale ordine, cosa lasciare fuori.

[English](README.md) · Italiano &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/03-steering-the-model/12-context-engineering/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/context-engineering)

## Perché ti serve

Il modello sa solo due cose: ciò che ha imparato in addestramento e ciò che gli metti davanti adesso. Quando un'applicazione sbaglia, molto spesso l'informazione giusta non era nel contesto, oppure c'era ma sepolta sotto trenta pagine irrilevanti.

## Come funziona

Considera il contesto un budget da distribuire tra voci in concorrenza: istruzioni, strumenti, documenti recuperati, cronologia, domanda, spazio per la risposta. Quattro mosse per gestirlo:

- **Selezionare**: solo ciò che serve a questa richiesta.
- **Ordinare**: parti stabili in testa per la cache, domanda in fondo vicino alla risposta.
- **Comprimere**: riassumere la cronologia vecchia conservando decisioni, vincoli e numeri.
- **Spostare fuori**: salvare risultati voluminosi su file e lasciare nel contesto solo un riferimento.

## Costruiscilo

Un assemblatore di contesto con priorità e budget. Le parti obbligatorie entrano sempre, le altre finché c'è posto, e ogni esclusione viene registrata.

```python
from dataclasses import dataclass

@dataclass
class Part:
    name: str
    text: str
    priority: int          # 0 = mandatory, higher = first to be dropped
    position: int          # where it goes in the prompt, stable parts first

def tokens(text): return max(1, len(text) // 4)     # rough; use the real tokenizer in production

def assemble(parts, window, reserve_for_answer):
    budget = window - reserve_for_answer
    kept, dropped = [], []
    for p in sorted(parts, key=lambda p: p.priority):
        cost = tokens(p.text)
        if cost <= budget: kept.append(p); budget -= cost
        elif p.priority == 0: raise ValueError(f"mandatory part {p.name!r} does not fit")
        else: dropped.append(p.name)
    prompt = "\n\n".join(f"<{p.name}>\n{p.text}\n</{p.name}>" for p in sorted(kept, key=lambda p: p.position))
    return prompt, dropped, budget

parts = [
    Part("instructions", "Answer from the documents. Say so when they are not enough. " * 4, 0, 0),
    Part("doc_1", "Refunds are accepted within 30 days. " * 20, 1, 1),
    Part("doc_2", "Shipping takes 3 to 5 days. " * 20, 2, 2),
    Part("doc_3", "The company was founded in 1998. " * 60, 5, 3),
    Part("history_summary", "Customer bought on 3 May, order 8812, wants a refund.", 1, 4),
    Part("question", "Can I still return it?", 0, 9),
]
prompt, dropped, left = assemble(parts, window=800, reserve_for_answer=300)
print("dropped:", dropped, "| tokens left:", left)
print("order  :", [line.strip("<>") for line in prompt.splitlines() if line.startswith("<") and "/" not in line])
```

Eseguilo: `python learn.py run 12`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
dropped: ['doc_3'] | tokens left: 97
order  : ['instructions', 'doc_1', 'doc_2', 'history_summary', 'question']
```

## In produzione

Registra il contesto esatto inviato a ogni chiamata, non solo la risposta: è il primo posto in cui guardare quando qualcosa va storto. Per le conversazioni lunghe riassumi a soglia, per esempio al 70% del budget, e conserva gli ultimi scambi parola per parola. Verifica il riassunto con domande su fatti specifici: i dettagli numerici sono i primi a sparire.

## Dove si rompe

- **Fonti in contraddizione.** Due versioni della stessa policy nel contesto e il modello ne sceglie una a caso. Metti data e precedenza.
- **Residui di tentativi falliti.** Un errore lasciato nella cronologia influenza tutte le risposte successive.
- **Troppi strumenti.** Ogni definizione occupa token e aumenta la probabilità di scegliere quello sbagliato.

## Esercizio: Compattare una conversazione

Le conversazioni lunghe non ci stanno per sempre. Comprimi la parte centrale conservando ciò che conta: il messaggio di sistema, gli ultimi turni e i risultati degli strumenti insieme alla chiamata che li ha prodotti, perché molte API rifiutano un risultato orfano.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 12
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Su un'applicazione LLM, tua o di esempio, togli una parte del contesto alla volta e rimisura la qualità su 20 casi. **È fatto quando** hai una tabella "parte, token, effetto sul punteggio" e hai eliminato almeno una parte inutile.

## Controlla di aver capito

**1. La finestra è di un milione di token. Conviene riempirla?**

- **A.** No: costo e latenza crescono e l'attenzione si disperde
- **B.** Sì, più contesto è sempre meglio
- **C.** Sì, ma solo con testo in inglese

<details>
<summary>Risposta</summary>

**A.** Il limite tecnico non è il punto di lavoro ottimale.

</details>

**2. Perché mettere in testa le parti che non cambiano?**

- **A.** Il modello legge solo l'inizio
- **B.** Per leggibilità
- **C.** Per sfruttare la cache dei prefissi

<details>
<summary>Risposta</summary>

**C.** La cache riusa solo il prefisso identico: una data in cima la invalida a ogni richiesta.

</details>

## Per approfondire

- [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172)
- [Anthropic: Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)

---

[← 11. Output strutturati che non si rompono](../11-structured-outputs/README.it.md) &nbsp;·&nbsp; [13. Costo e latenza: fare i conti prima →](../13-llm-cost-latency/README.it.md)
