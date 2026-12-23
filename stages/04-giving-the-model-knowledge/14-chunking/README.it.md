[AI Engineer from scratch](../../../README.it.md) / [RAG e ricerca nei documenti](../README.it.md)

# Chunking: dividere i documenti senza perdere il senso

Parsing, struttura e chunk con il loro contesto: la qualità di un RAG si decide qui.

[English](README.md) · Italiano &nbsp;|&nbsp; 65 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/04-giving-the-model-knowledge/14-chunking/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/chunking)

## A cosa serve

Quando un sistema RAG risponde male, viene istintivo cambiare modello. Quasi sempre però il problema è più a monte: una tabella diventata un ammasso di numeri, una clausola separata dalla sua eccezione, un paragrafo che dice "come sopra" quando sopra non c'è più niente.

## Come funziona

La pipeline ha tre fasi.

1. **Estrazione**: da PDF o HTML si passa a testo strutturato, mantenendo titoli, elenchi e tabelle.
2. **Divisione**: si taglia lungo i confini naturali, cioè sezioni e paragrafi, e a lunghezza fissa solo quando non c'è alternativa. Un piccolo overlap evita di spezzare un concetto a metà.
3. **Arricchimento**: a ogni chunk si aggiungono i titoli delle sezioni che lo contengono, la fonte, la data e i permessi.

Un'altra buona idea è separare quello che **cerchi** da quello che **mostri** al modello: indicizzi chunk piccoli e precisi, ma al modello passi l'intera sezione da cui provengono.

## Scriviamo il codice

Scriviamo uno splitter per Markdown che rispetta la gerarchia dei titoli e la riporta in ogni chunk.

```python
import re
from dataclasses import dataclass

@dataclass
class Chunk:
    path: str        # "Handbook > Refunds > Digital goods"
    text: str
    section: int     # parent section, to expand after retrieval

    @property
    def indexed(self): return f"{self.path}\n{self.text}"

def split_markdown(md, max_chars=220):
    path, sections, buf = [], [], []
    def flush():
        body = "\n".join(buf).strip()
        if body: sections.append((" > ".join(path), body))
        buf.clear()
    for line in md.splitlines():
        h = re.match(r"(#+)\s+(.*)", line)
        if h:
            flush()
            path[:] = path[:len(h[1]) - 1] + [h[2]]
        else: buf.append(line)
    flush()
    chunks = []
    for n, (p, body) in enumerate(sections):
        cur = ""
        for para in re.split(r"\n\s*\n", body):
            if cur and len(cur) + len(para) > max_chars:
                chunks.append(Chunk(p, cur, n)); cur = ""
            cur = f"{cur}\n\n{para}".strip()
        chunks.append(Chunk(p, cur, n))
    return chunks, sections

doc = """# Handbook
## Refunds
Physical goods can be returned within 30 days.

The customer pays for shipping.
### Digital goods
Refunds are possible only before the first download.
## Security
Passwords expire every 180 days.
"""
chunks, sections = split_markdown(doc)
for c in chunks: print(repr(c.indexed))

hit = next(c for c in chunks if "first download" in c.text)
print("\nretrieved small, shown whole ->", sections[hit.section])
assert hit.path == "Handbook > Refunds > Digital goods"
```

Per eseguirlo: `python learn.py run 14`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
'Handbook > Refunds\nPhysical goods can be returned within 30 days.\n\nThe customer pays for shipping.'
'Handbook > Refunds > Digital goods\nRefunds are possible only before the first download.'
'Handbook > Security\nPasswords expire every 180 days.'

retrieved small, shown whole -> ('Handbook > Refunds > Digital goods', 'Refunds are possible only before the first download.')
```

## In produzione

Prima di toccare i parametri, leggiti 30 chunk presi a caso: è il controllo che rende di più in tutto il progetto. Con le tabelle, ripeti l'intestazione in ogni chunk oppure trasforma ogni riga in una frase. Dai a ogni chunk un ID stabile ricavato dal contenuto, così potrai aggiornare solo quello che è cambiato.

## Errori tipici

- **Permessi dimenticati.** Se il filtro sugli accessi non è nell'indice, prima o poi qualcuno leggerà gli stipendi dei colleghi. Il filtro va applicato durante la ricerca, non dopo.
- **PDF a due colonne** letti riga per riga: le frasi delle due colonne si mescolano.
- **Versioni superate.** Se nell'indice convivono documenti vecchi e nuovi, alla stessa domanda danno risposte opposte.

## Esercizio: Chunk con overlap che non spezzano le frasi

Dividi un testo in chunk fatti di frasi intere e ripeti le ultime all'inizio del chunk successivo, così non perdi le risposte che cadono a cavallo tra due chunk. L'errore classico è il loop infinito che si crea quando l'overlap occupa l'intero chunk.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 14
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Prendi cinque documenti veri e confronta tre strategie: lunghezza fissa, divisione per titoli, divisione per titoli con la gerarchia riportata nel chunk. **Hai finito quando** hai 20 domande, ognuna con il passaggio corretto annotato, e la recall@5 di ogni strategia.

## Mettiti alla prova

**1. Il chunk 'Il limite è 30 giorni.' viene recuperato ma non aiuta. Perché?**

- **A.** È troppo lungo
- **B.** L'embedding non funziona
- **C.** Ha perso il titolo che diceva di quale limite si parla

<details>
<summary>Risposta</summary>

**C.** Se davanti al chunk aggiungi il titolo e la sua posizione nel documento, il testo torna ad avere senso.

</details>

**2. Come si sceglie la dimensione dei chunk?**

- **A.** 512 token, che è lo standard
- **B.** Provando più valori sulle proprie domande
- **C.** Usando il massimo consentito dal modello

<details>
<summary>Risposta</summary>

**B.** Dipende dai documenti e dalle domande: solo misurando la recall puoi saperlo.

</details>

## Per approfondire

- [Anthropic: Introducing Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval)
- [Docling: document parsing](https://docling-project.github.io/docling/)

---

[← 13. Costi e latenza degli LLM](../../03-steering-the-model/13-llm-cost-latency/README.it.md) &nbsp;·&nbsp; [15. Hybrid search e reranking →](../15-hybrid-search/README.it.md)
