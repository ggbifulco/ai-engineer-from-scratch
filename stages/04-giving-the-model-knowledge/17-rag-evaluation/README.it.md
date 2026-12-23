[AI Engineer from scratch](../../../README.it.md) / [RAG e ricerca nei documenti](../README.it.md)

# Valutare un sistema RAG

Recall, MRR e faithfulness: come capire se l'errore sta nella ricerca o nella generazione.

[English](README.md) · Italiano &nbsp;|&nbsp; 65 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/04-giving-the-model-knowledge/17-rag-evaluation/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/rag-evaluation)

## A cosa serve

I sistemi RAG peggiorano a forza di "mi sembra meglio", perché ogni modifica sistema la domanda che hai appena provato. Bastano poche domande annotate per discutere di numeri invece che di impressioni e, soprattutto, per capire **dove** intervenire.

## Come funziona

Le due metà del sistema si valutano separatamente.

**Retrieval**, senza chiamare nessun LLM:
- *Recall@k*: il passaggio giusto è tra i primi k risultati?
- *MRR*: in media, quanto in alto compare? (`1 / posizione`)

**Generazione**, dato il contesto:
- *Faithfulness*: ogni affermazione è supportata dalle fonti?
- *Correttezza*: la risposta coincide con quella attesa?
- *Astensione*: il sistema tace quando deve?

Incrociando questi dati, ogni errore finisce in una categoria precisa: passaggio non recuperato, recuperato ma ignorato, risposta inventata, astensione ingiustificata.

## Scriviamo il codice

Calcoliamo le metriche di retrieval, classifichiamo gli errori e aggiungiamo un intervallo di confidenza con il bootstrap, per non esultare troppo presto.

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

Per eseguirlo: `python learn.py run 17`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
recall@1 0.5
recall@3 0.75
MRR      0.625
correct  33%  (95% interval 21% to 48%, n=48)
[('ok', 16), ('retrieved but misused', 8), ('not retrieved', 8), ('needless abstention', 8), ('invented an answer', 8)]
```

## In produzione

Parti da 50 domande vere, prese dai log o dal supporto, e aggiungi un caso nuovo ogni volta che un utente segnala un problema. Le domande generate da un LLM a partire dai documenti sono comode, ma troppo facili, perché usano le stesse parole del testo. Se usi un modello come giudice, controlla prima quanto è d'accordo con te su un campione che hai etichettato a mano.

## Errori tipici

- **Ottimizzare sul test set.** Dopo venti iterazioni sulle stesse domande hai imparato a memoria il test. Tieni da parte alcune domande e usale solo alla fine.
- **Guardare solo la media.** Un 85% complessivo può nascondere un 20% sulle domande in una certa lingua.
- **Passaggi equivalenti non annotati.** La risposta si trovava in due documenti, ma tu ne accetti solo uno.

## Esercizio: nDCG e astensione

La recall ti dice se il passaggio giusto è stato trovato, non se era primo o quinto. Implementa l'nDCG con rilevanza a più livelli, poi misura l'astensione: un sistema che risponde sempre e uno che non risponde mai sono ugualmente inutili.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 17
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Applica questa analisi al tuo RAG. **Hai finito quando** conosci la distribuzione degli errori per categoria, hai corretto solo la più frequente e hai dimostrato il miglioramento con un intervallo di confidenza.

## Mettiti alla prova

**1. La recall@5 è alta ma le risposte sono sbagliate. Dove guardi?**

- **A.** Alla generazione e all'ordine del contesto
- **B.** Al modello di embedding
- **C.** Alla dimensione dell'indice

<details>
<summary>Risposta</summary>

**A.** Il passaggio giusto c'era: il modello l'ha ignorato o l'ha interpretato male.

</details>

**2. Hai 30 domande di test e passi dal 70% al 77%. È un miglioramento?**

- **A.** Sì, di sicuro
- **B.** No, è un peggioramento
- **C.** Non si può dire: sono due domande di differenza

<details>
<summary>Risposta</summary>

**C.** Con così pochi casi l'intervallo di confidenza è più ampio del miglioramento.

</details>

## Per approfondire

- [Ragas documentation](https://docs.ragas.io/)
- [BEIR: A Heterogeneous Benchmark for Information Retrieval](https://arxiv.org/abs/2104.08663)

---

[← 16. Un RAG che cita le fonti e sa dire "non lo so"](../16-rag-pipeline/README.it.md) &nbsp;·&nbsp; [18. Come funziona un agente →](../../05-agents-that-act/18-agent-loop/README.it.md)
