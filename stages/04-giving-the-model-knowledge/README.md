[AI Engineer from scratch](../../README.md)

# Stage 4: Giving the model knowledge

A RAG system that finds, cites and knows when to stay quiet.

English · [Italiano](README.it.md)

## Lessons

- **14. [Splitting documents without splitting meaning](14-chunking/README.md)** (65 min): Parsing, structure and chunks with context: RAG quality is decided here.
- **15. [Hybrid search and reranking](15-hybrid-search/README.md)** (75 min): BM25 plus vectors plus a final re-ordering: each covers the other's blind spots.
- **16. [RAG with citations and the nerve to say 'I don't know'](16-rag-pipeline/README.md)** (75 min): Grounded generation, verified citations and abstention.
- **17. [Measuring a RAG system](17-rag-evaluation/README.md)** (65 min): Recall, MRR and faithfulness: telling search failures from generation failures.

## Project: Assistant over real documents

Questions and answers with verified quotes over at least 200 pages from a domain you know.

About 16 hours. **Done when:**

- [ ] 50 annotated questions with recall and correctness
- [ ] Abstains on at least 9 of 10 unanswerable questions
- [ ] Every quote opens the exact spot in the source
