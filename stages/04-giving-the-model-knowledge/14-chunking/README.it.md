[AI Engineer from scratch](../../../README.it.md) / [Dare conoscenza al modello](../README.it.md)

# Spezzare i documenti senza spezzare il senso

Parsing, struttura e frammenti con contesto: la qualità del RAG si decide qui.

[English](README.md) · Italiano &nbsp;|&nbsp; 65 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/04-giving-the-model-knowledge/14-chunking/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/chunking)

## Perché ti serve

Quando un sistema RAG risponde male, l'istinto è cambiare modello. Più spesso il problema è a monte: una tabella diventata zuppa di numeri, una clausola separata dalla sua eccezione, un paragrafo che dice "come sopra" senza più un sopra.

## Come funziona

La pipeline ha tre passaggi.

1. **Estrazione**: da PDF o HTML a testo strutturato, conservando titoli, liste e tabelle.
2. **Divisione**: lungo i confini naturali (sezioni, paragrafi) e solo se necessario a lunghezza fissa. Una piccola sovrapposizione evita di tagliare un'idea a metà.
3. **Arricchimento**: a ogni frammento si aggiungono percorso dei titoli, fonte, data, permessi.

Un'idea molto utile è separare ciò che **cerchi** da ciò che **mostri** al modello: indicizzi frammenti piccoli e precisi, ma passi al modello la sezione intera da cui provengono.

## Costruiscilo

Un divisore per Markdown che rispetta la gerarchia dei titoli e porta con sé il contesto.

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

Eseguilo: `python learn.py run 14`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
'Handbook > Refunds\nPhysical goods can be returned within 30 days.\n\nThe customer pays for shipping.'
'Handbook > Refunds > Digital goods\nRefunds are possible only before the first download.'
'Handbook > Security\nPasswords expire every 180 days.'

retrieved small, shown whole -> ('Handbook > Refunds > Digital goods', 'Refunds are possible only before the first download.')
```

## In produzione

Prima di toccare i parametri, leggi con i tuoi occhi 30 frammenti a caso. È l'ispezione più redditizia di tutto il progetto. Per le tabelle, ripeti l'intestazione in ogni frammento o trasforma ogni riga in una frase. Dai a ogni frammento un identificativo stabile derivato dal contenuto: potrai aggiornare solo ciò che è cambiato.

## Dove si rompe

- **Permessi dimenticati.** Se il filtro sugli accessi non è nell'indice, prima o poi qualcuno legge gli stipendi. Filtra durante la ricerca, non dopo.
- **PDF a due colonne** letti riga per riga: le frasi si intrecciano.
- **Versioni superate.** Documenti vecchi e nuovi convivono e rispondono in modo opposto.

## Esercizio: Chunk sovrapposti che rispettano le frasi

Dividi un testo in chunk fatti di frasi intere, ripetendo le ultime all'inizio del chunk seguente, così una risposta a cavallo non va persa. L'errore classico è un ciclo infinito quando la sovrapposizione si mangia tutto il chunk.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 14
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Prendi cinque documenti veri e confronta tre strategie: lunghezza fissa, per titoli, per titoli con percorso anteposto. **È fatto quando** hai 20 domande con il passaggio corretto annotato e il recall a 5 di ciascuna strategia.

## Controlla di aver capito

**1. Il frammento 'Il limite è 30 giorni.' viene recuperato ma non aiuta. Perché?**

- **A.** È troppo lungo
- **B.** L'embedding è rotto
- **C.** Ha perso il titolo che diceva di quale limite si parla

<details>
<summary>Risposta</summary>

**C.** Anteporre titolo e percorso al frammento gli restituisce il significato.

</details>

**2. Come scegli la dimensione dei frammenti?**

- **A.** 512 token, è lo standard
- **B.** Provando più valori sulle tue domande
- **C.** La massima ammessa dal modello

<details>
<summary>Risposta</summary>

**B.** Dipende da documenti e domande: solo una misura di recall può dirlo.

</details>

## Per approfondire

- [Anthropic: Introducing Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval)
- [Docling: document parsing](https://docling-project.github.io/docling/)

---

[← 13. Costo e latenza: fare i conti prima](../../03-steering-the-model/13-llm-cost-latency/README.it.md) &nbsp;·&nbsp; [15. Ricerca ibrida e reranking →](../15-hybrid-search/README.it.md)
