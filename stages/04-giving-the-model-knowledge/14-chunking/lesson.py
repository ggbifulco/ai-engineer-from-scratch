"""Splitting documents without splitting meaning

Parsing, structure and chunks with context: RAG quality is decided here.
https://futureintelligence.space/academy/paths/ai-engineer/chunking
"""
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
