[AI Engineer from scratch](../../../README.it.md) / [Lavorare con gli LLM](../README.it.md)

# Context engineering: cosa dare al modello

I token a disposizione sono limitati: cosa inserire, in che ordine e cosa lasciare fuori.

[English](README.md) · Italiano &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/03-steering-the-model/12-context-engineering/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/context-engineering)

## A cosa serve

Il modello conosce solo due cose: quello che ha imparato durante il training e quello che gli passi in quel momento. Quando un'applicazione sbaglia, molto spesso l'informazione giusta non era nel contesto, oppure c'era ma in mezzo a trenta pagine che non c'entravano nulla.

## Come funziona

Pensa al contesto come a un budget da dividere tra istruzioni, tool, documenti recuperati, cronologia, domanda e spazio per la risposta. Per gestirlo hai quattro leve:

- **Selezionare**: inserisci solo quello che serve per questa richiesta.
- **Ordinare**: metti all'inizio le parti stabili, così sfrutti la cache, e la domanda in fondo, vicino alla risposta.
- **Comprimere**: riassumi la cronologia più vecchia, ma conserva decisioni, vincoli e numeri.
- **Spostare fuori**: salva su file i risultati voluminosi e lascia nel contesto solo un riferimento.

## Scriviamo il codice

Scriviamo una funzione che compone il contesto in base a priorità e budget. Le parti obbligatorie entrano sempre, le altre finché c'è spazio, e ogni esclusione viene registrata.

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

Per eseguirlo: `python learn.py run 12`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
dropped: ['doc_3'] | tokens left: 97
order  : ['instructions', 'doc_1', 'doc_2', 'history_summary', 'question']
```

## In produzione

Salva nei log il contesto esatto di ogni chiamata, non soltanto la risposta: quando qualcosa va storto è la prima cosa da guardare. Nelle conversazioni lunghe fai un riassunto al superamento di una soglia, per esempio il 70% del budget, e tieni gli ultimi messaggi parola per parola. Poi verifica il riassunto con qualche domanda su fatti precisi, perché i numeri sono i primi a perdersi.

## Errori tipici

- **Fonti che si contraddicono.** Se nel contesto ci sono due versioni della stessa policy, il modello ne sceglie una a caso. Indica la data e quale delle due prevale.
- **Tentativi falliti rimasti nella cronologia.** Un errore che resta lì condiziona tutte le risposte successive.
- **Troppi tool.** Ogni definizione occupa token e aumenta la probabilità che il modello scelga quello sbagliato.

## Esercizio: Riassumere una conversazione troppo lunga

Prima o poi una conversazione lunga non entra più nel contesto. Comprimi la parte centrale e conserva quello che conta: il system prompt, gli ultimi turni e i risultati dei tool insieme alle chiamate che li hanno prodotti. Molte API, infatti, rifiutano un risultato senza la sua chiamata.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 12
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Prendi un'applicazione LLM, tua o di esempio, togli una parte del contesto alla volta e misura di nuovo la qualità su 20 casi. **Hai finito quando** hai una tabella che riporta, per ogni parte, i token e l'effetto sul punteggio, e hai eliminato almeno una parte inutile.

## Mettiti alla prova

**1. La finestra di contesto è di un milione di token. Conviene riempirla?**

- **A.** No: costi e latenza crescono e il modello si disperde
- **B.** Sì, più contesto c'è meglio è
- **C.** Sì, ma solo con testo in inglese

<details>
<summary>Risposta</summary>

**A.** Che una cosa sia possibile non vuol dire che convenga.

</details>

**2. Perché le parti che non cambiano vanno messe all'inizio?**

- **A.** Perché il modello legge solo l'inizio
- **B.** Per una questione di leggibilità
- **C.** Per sfruttare il prompt caching

<details>
<summary>Risposta</summary>

**C.** La cache funziona solo se il prefisso è identico: basta una data in cima per invalidarla a ogni richiesta.

</details>

## Per approfondire

- [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172)
- [Anthropic: Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)

---

[← 11. Output strutturati affidabili](../11-structured-outputs/README.it.md) &nbsp;·&nbsp; [13. Costi e latenza degli LLM →](../13-llm-cost-latency/README.it.md)
