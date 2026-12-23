[AI Engineer from scratch](../../../README.md) / [Giving the model knowledge](../README.md)

# Splitting documents without splitting meaning

Parsing, structure and chunks with context: RAG quality is decided here.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 65 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/04-giving-the-model-knowledge/14-chunking/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ai-engineer/chunking)

## Why you need it

When a RAG system answers badly, the instinct is to change model. More often the problem is upstream: a table turned into a soup of numbers, a clause separated from its exception, a paragraph saying "as above" with no above left.

## How it works

The pipeline has three stages.

1. **Extraction**: from PDF or HTML to structured text, preserving headings, lists and tables.
2. **Splitting**: along natural boundaries (sections, paragraphs) and only when needed at a fixed length. A small overlap avoids cutting an idea in half.
3. **Enrichment**: each chunk gets its heading path, source, date, permissions.

A very useful idea is to separate what you **search** from what you **show** the model: index small, precise chunks, but pass the model the whole section they came from.

## Build it

A Markdown splitter that respects the heading hierarchy and carries context along.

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

Run it: `python learn.py run 14`. On a laptop CPU it prints (times will differ):

```text
'Handbook > Refunds\nPhysical goods can be returned within 30 days.\n\nThe customer pays for shipping.'
'Handbook > Refunds > Digital goods\nRefunds are possible only before the first download.'
'Handbook > Security\nPasswords expire every 180 days.'

retrieved small, shown whole -> ('Handbook > Refunds > Digital goods', 'Refunds are possible only before the first download.')
```

## In production

Before touching parameters, read 30 random chunks with your own eyes. It is the most profitable inspection in the whole project. For tables, repeat the header in each chunk or turn each row into a sentence. Give each chunk a stable id derived from its content: you can then update only what changed.

## Where it breaks

- **Forgotten permissions.** If access filters are not in the index, sooner or later someone reads the salaries. Filter during the search, not after.
- **Two-column PDFs** read line by line: sentences interleave.
- **Superseded versions.** Old and new documents coexist and answer in opposite ways.

## Exercise: Overlapping chunks that respect sentences

Cut a text into chunks made of whole sentences, repeating the last ones at the start of the next chunk so an answer across the border is not lost. The classic bug is an infinite loop when the overlap swallows the whole chunk.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 14
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Take five real documents and compare three strategies: fixed length, by headings, by headings with the path prefixed. **Done when** you have 20 questions with the correct passage annotated and recall at 5 for each strategy.

## Check your understanding

**1. The chunk 'The limit is 30 days.' is retrieved but does not help. Why?**

- **A.** It is too long
- **B.** The embedding is broken
- **C.** It lost the heading that said which limit

<details>
<summary>Answer</summary>

**C.** Prefixing the chunk with its title and path gives the meaning back.

</details>

**2. How do you choose the chunk size?**

- **A.** 512 tokens, it is the standard
- **B.** By testing several values on your questions
- **C.** The maximum the model accepts

<details>
<summary>Answer</summary>

**B.** It depends on documents and questions: only a recall measurement can tell.

</details>

## Go deeper

- [Anthropic: Introducing Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval)
- [Docling: document parsing](https://docling-project.github.io/docling/)

---

[← 13. Cost and latency: do the maths first](../../03-steering-the-model/13-llm-cost-latency/README.md) &nbsp;·&nbsp; [15. Hybrid search and reranking →](../15-hybrid-search/README.md)
