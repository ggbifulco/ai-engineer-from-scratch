[AI Engineer from scratch](../../../README.it.md) / [Dare conoscenza al modello](../README.it.md)

# Misurare un sistema RAG

Recall, MRR e fedeltà: capire se ha sbagliato la ricerca o la generazione.

[English](README.md) · Italiano &nbsp;|&nbsp; 65 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/04-giving-the-model-knowledge/17-rag-evaluation/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/rag-evaluation)

## Perché ti serve

"Mi sembra meglio" è il modo in cui i sistemi RAG peggiorano. Ogni modifica aggiusta la domanda che hai appena provato. Un piccolo insieme di domande annotate trasforma le discussioni in numeri e, soprattutto, dice **dove** intervenire.

## Come funziona

Valuta le due metà separatamente.

**Ricerca**, senza chiamare alcun LLM:
- *Recall a k*: il passaggio giusto è tra i primi k?
- *MRR*: quanto in alto compare, in media? (`1 / posizione`)

**Generazione**, dato il contesto:
- *Fedeltà*: ogni affermazione è sostenuta dalle fonti?
- *Correttezza*: coincide con la risposta attesa?
- *Astensione*: tace quando deve?

Combinandole, ogni errore finisce in una casella precisa: non recuperato, recuperato ma ignorato, inventato, astensione fuori luogo.

## Costruiscilo

Metriche di ricerca, diagnosi degli errori e un intervallo di confidenza via bootstrap per non esultare troppo presto.

```python
import random
from collections import Counter
random.seed(0)

# gold: id of the right passage (None = unanswerable). ranked: what the search returned.
runs = [
  dict(gold="a", ranked=["a", "x", "y"], abstained=False, correct=True),
  dict(gold="b", ranked=["x", "b", "y"], abstained=False, correct=False),
  dict(gold="c", ranked=["x", "y", "z"], abstained=False, correct=False),
  dict(gold="d", ranked=["d", "x", "y"], abstained=True,  correct=False),
  dict(gold=None, ranked=["x", "y", "z"], abstained=True, correct=True),
  dict(gold=None, ranked=["x", "y", "z"], abstained=False, correct=False),
] * 8

def recall_at(r, k): return float(r["gold"] in r["ranked"][:k])
def rr(r): return 1 / (r["ranked"].index(r["gold"]) + 1) if r["gold"] in r["ranked"] else 0.0

def diagnose(r):
    if r["correct"]: return "ok"
    if r["gold"] is None: return "invented an answer"
    if not recall_at(r, 3): return "not retrieved"
    return "needless abstention" if r["abstained"] else "retrieved but misused"

def bootstrap(values, n=2000):
    means = sorted(sum(random.choices(values, k=len(values))) / len(values) for _ in range(n))
    return means[int(n * .025)], means[int(n * .975)]

answerable = [r for r in runs if r["gold"]]
print("recall@1", sum(recall_at(r, 1) for r in answerable) / len(answerable))
print("recall@3", sum(recall_at(r, 3) for r in answerable) / len(answerable))
print("MRR     ", sum(map(rr, answerable)) / len(answerable))
ok = [float(r["correct"]) for r in runs]
lo, hi = bootstrap(ok)
print(f"correct  {sum(ok) / len(ok):.0%}  (95% interval {lo:.0%} to {hi:.0%}, n={len(ok)})")
print(Counter(map(diagnose, runs)).most_common())
```

Eseguilo: `python learn.py run 17`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
recall@1 0.5
recall@3 0.75
MRR      0.625
correct  33%  (95% interval 21% to 48%, n=48)
[('ok', 16), ('retrieved but misused', 8), ('not retrieved', 8), ('needless abstention', 8), ('invented an answer', 8)]
```

## In produzione

Parti da 50 domande vere, prese dai log o dal supporto, e aggiungi ogni segnalazione degli utenti come nuovo caso. Le domande generate da un LLM a partire dai documenti sono comode ma troppo facili: usano le stesse parole del testo. Se usi un modello come giudice, verifica prima quanto è d'accordo con te su un campione etichettato a mano.

## Dove si rompe

- **Ottimizzare sul test.** Dopo venti iterazioni sulle stesse domande misuri la tua memoria. Tieni una parte nascosta.
- **Una sola media.** Un 85% complessivo può nascondere un 20% sulle domande in una certa lingua.
- **Passaggi equivalenti non annotati.** La risposta era in due documenti e tu ne accetti uno solo.

## Esercizio: nDCG e il costo del silenzio

Il recall dice se il passaggio giusto è stato trovato, non se era primo o quinto. Implementa l'nDCG per rilevanza graduata, poi misura l'astensione: un sistema che risponde sempre e uno che non risponde mai sono entrambi inutili.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 17
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Applica la diagnosi al tuo RAG. **È fatto quando** hai la distribuzione degli errori per categoria, correggi solo la più numerosa e dimostri il miglioramento con un intervallo di confidenza.

## Controlla di aver capito

**1. Recall a 5 alta, risposte sbagliate. Dove guardi?**

- **A.** Alla generazione e all'ordine del contesto
- **B.** Al modello di embedding
- **C.** Alla dimensione dell'indice

<details>
<summary>Risposta</summary>

**A.** Il passaggio giusto c'era: è stato ignorato o interpretato male.

</details>

**2. Hai 30 domande di test e passi dal 70% al 77%. È un miglioramento?**

- **A.** Sì, sicuramente
- **B.** No, è un peggioramento
- **C.** Non si può dire: sono due domande di differenza

<details>
<summary>Risposta</summary>

**C.** Con pochi casi l'intervallo di incertezza è più largo del guadagno.

</details>

## Per approfondire

- [Ragas documentation](https://docs.ragas.io/)
- [BEIR: A Heterogeneous Benchmark for Information Retrieval](https://arxiv.org/abs/2104.08663)

---

[← 16. RAG con citazioni e il coraggio di dire 'non lo so'](../16-rag-pipeline/README.it.md) &nbsp;·&nbsp; [18. Il ciclo di un agente →](../../05-agents-that-act/18-agent-loop/README.it.md)
