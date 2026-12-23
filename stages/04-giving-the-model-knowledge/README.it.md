[AI Engineer from scratch](../../README.it.md)

# Modulo 4: RAG e ricerca nei documenti

Un sistema RAG che trova le informazioni giuste, cita le fonti e sa dire quando non ha la risposta.

[English](README.md) · Italiano

## Lezioni

- **14. [Chunking: dividere i documenti senza perdere il senso](14-chunking/README.it.md)** (65 min): Parsing, struttura e chunk con il loro contesto: la qualità di un RAG si decide qui.
- **15. [Hybrid search e reranking](15-hybrid-search/README.it.md)** (75 min): BM25, vettori e un riordino finale: ogni metodo copre i punti deboli dell'altro.
- **16. [Un RAG che cita le fonti e sa dire "non lo so"](16-rag-pipeline/README.it.md)** (75 min): Risposte basate sui documenti, citazioni verificate e astensione quando l'informazione non c'è.
- **17. [Valutare un sistema RAG](17-rag-evaluation/README.it.md)** (65 min): Recall, MRR e faithfulness: come capire se l'errore sta nella ricerca o nella generazione.

## Progetto: Un assistente che risponde su documenti veri

Risponde alle domande con citazioni verificate, usando almeno 200 pagine su un argomento che conosci bene.

Circa 16 ore. **Hai finito quando:**

- [ ] 50 domande annotate, con recall e correttezza delle risposte
- [ ] Su 10 domande senza risposta, almeno 9 volte dice di non saperlo
- [ ] Ogni citazione porta al punto esatto della fonte
