<p align="center">
  <a href="https://futureintelligence.space/academy/paths/ai-engineer"><img src="assets/banner.svg" alt="AI Engineer from scratch" width="100%"></a>
</p>

<p align="center">
  <a href="https://github.com/ggbifulco/ai-engineer-from-scratch/actions/workflows/tests.yml"><img src="https://img.shields.io/github/actions/workflow/status/ggbifulco/ai-engineer-from-scratch/tests.yml?branch=main&style=flat-square&label=tests&labelColor=0a0a0b" alt="tests"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-5b9dff?style=flat-square&labelColor=0a0a0b" alt="Python 3.11+">
  <a href="#licenza"><img src="https://img.shields.io/badge/licenza-MIT%20%2B%20CC%20BY%204.0-5b9dff?style=flat-square&labelColor=0a0a0b" alt="MIT + CC BY 4.0"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <b>Italiano</b> &nbsp;|&nbsp; <a href="https://futureintelligence.space/academy/paths/ai-engineer">Leggilo sul sito</a> &nbsp;|&nbsp; <a href="#programma">Programma</a>
</p>

Parti costruendo un piccolo GPT, poi impari a lavorare con i modelli grandi: RAG, agenti, valutazione, costi. Ogni tecnica la scrivi prima da zero e poi la ritrovi nei tool usati in produzione.

- **Prima scrivi il codice, poi usi il framework.** Ogni tecnica parte da poche righe di Python leggibile. Solo dopo vedi come si fa in produzione.
- **Ogni esercizio ha i suoi test.** Tu scrivi le funzioni, i test ti dicono se sono corrette. Per tutti e 27 gli esercizi c'è anche la soluzione.
- **Non servono né GPU né API key.** Tutte le lezioni e tutti gli esercizi girano su un normale portatile.
- **Si parla anche di quello che va storto.** Ogni lezione spiega gli errori più comuni nei progetti reali.

<img src="assets/result.it.svg" alt="Il risultato di una lezione del corso" width="100%">

<sub>Risultato reale della lezione 8. Il modello è un transformer a due layer, addestrato sulla CPU di un portatile e scritto da te, riga per riga.</sub>

## Per iniziare

Se vuoi provare senza installare niente, [apri la lezione 1 in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/01-the-foundations-that-matter/01-numpy-vectors/lesson.ipynb). Per lavorare sul tuo computer ti serve Python 3.11 o una versione successiva:

```bash
git clone https://github.com/ggbifulco/ai-engineer-from-scratch.git
cd ai-engineer-from-scratch
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python learn.py next
```

## Com'è fatta una lezione

```text
stages/01-the-foundations-that-matter/01-numpy-vectors/
├── README.it.md      a cosa serve, come funziona, errori tipici, quiz
├── lesson.py         il codice della lezione, pronto da eseguire
├── lesson.ipynb      la stessa lezione in formato notebook
├── exercise.py       l'esercizio da completare
├── test_exercise.py  i test per verificare il tuo codice
└── solution.py       la soluzione, da guardare alla fine
```

| Comando | Che cosa fa |
|---|---|
| `python learn.py` | Mostra i tuoi progressi |
| `python learn.py next` | Ti dice qual è il prossimo passo |
| `python learn.py run 5` | Esegue il codice della lezione 5 |
| `python learn.py check 5` | Lancia i test sul tuo esercizio 5 e, se passano, lo segna come completato |
| `pytest --solution` | Lancia i test su tutte le soluzioni |

## Programma

<img src="assets/roadmap.it.svg" alt="I sei moduli del corso" width="100%">

Il corso richiede circa 33 ore per le lezioni e 96 per i progetti. Prerequisiti: Python di base.

### 1. Le basi che servono davvero

Solo la matematica che userai: array, probabilità, gradienti e una rete neurale scritta a mano.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 1 | [NumPy: ragionare per vettori](stages/01-the-foundations-that-matter/01-numpy-vectors/README.it.md) | Shape, broadcasting e operazioni vettoriali: le basi per leggere e scrivere qualsiasi codice di machine learning. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/01-the-foundations-that-matter/01-numpy-vectors/lesson.ipynb) |
| 2 | [La probabilità che serve nel machine learning](stages/01-the-foundations-that-matter/02-probability-for-ml/README.it.md) | Verosimiglianza, entropia e cross-entropy: da dove arrivano le loss che usi tutti i giorni. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/01-the-foundations-that-matter/02-probability-for-ml/lesson.ipynb) |
| 3 | [Gradienti e autodiff da zero](stages/01-the-foundations-that-matter/03-gradients-autodiff/README.it.md) | Un motore di differenziazione automatica in 50 righe, basato sullo stesso principio di PyTorch. | 100&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/01-the-foundations-that-matter/03-gradients-autodiff/lesson.ipynb) |
| 4 | [Una rete neurale completa in NumPy](stages/01-the-foundations-that-matter/04-neural-network/README.it.md) | Forward, backpropagation e training su dati non lineari, senza usare framework. | 100&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/01-the-foundations-that-matter/04-neural-network/lesson.ipynb) |

**Progetto: [Riconoscere cifre scritte a mano, senza framework](stages/01-the-foundations-that-matter/README.it.md).** Una pagina web in cui disegni una cifra e la tua rete, scritta solo con NumPy, ti dice qual è e quanto è sicura della risposta.

### 2. Come funziona un LLM

Token, embedding, attention, training e generazione: tutto quello che c'è dentro un modello linguistico.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 5 | [Tokenizzazione: scrivi il tuo BPE](stages/02-inside-an-llm/05-tokenization-bpe/README.it.md) | Come si passa dal testo ai numeri, e perché l'italiano costa più dell'inglese. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/02-inside-an-llm/05-tokenization-bpe/lesson.ipynb) |
| 6 | [Embedding: rappresentare il significato con i vettori](stages/02-inside-an-llm/06-embeddings/README.it.md) | Come si ricavano dal contesto, come si confrontano e come si usano per la ricerca semantica. | 80&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/02-inside-an-llm/06-embeddings/lesson.ipynb) |
| 7 | [L'attention, un tensore alla volta](stages/02-inside-an-llm/07-attention/README.it.md) | Query, key, value, maschera causale e multi-head: il meccanismo al centro di ogni transformer. | 100&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/02-inside-an-llm/07-attention/lesson.ipynb) |
| 8 | [Addestra un piccolo GPT](stages/02-inside-an-llm/08-mini-gpt/README.it.md) | Un transformer generativo completo in circa 60 righe, dai singoli caratteri alle frasi. | 120&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/02-inside-an-llm/08-mini-gpt/lesson.ipynb) |
| 9 | [Dalle probabilità al testo: sampling e decoding](stages/02-inside-an-llm/09-sampling-decoding/README.it.md) | Temperatura, top-p e min-p: i parametri che decidono se il testo sarà monotono o delirante. | 50&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/02-inside-an-llm/09-sampling-decoding/lesson.ipynb) |

**Progetto: [Il tuo primo modello linguistico](stages/02-inside-an-llm/README.it.md).** Scrivi tokenizer, modello e generazione, fai il training su un corpus a tua scelta e pubblica il risultato con una demo.

### 3. Lavorare con gli LLM

Come ottenere risultati affidabili da un modello che non hai addestrato tu.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 10 | [Il prompt come un contratto](stages/03-steering-the-model/10-prompt-contracts/README.it.md) | Requisiti, esempi e casi limite: come scrivere istruzioni che si possono testare. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/03-steering-the-model/10-prompt-contracts/lesson.ipynb) |
| 11 | [Output strutturati affidabili](stages/03-steering-the-model/11-structured-outputs/README.it.md) | Schema, validazione e correzione automatica: come ottenere dal testo libero dati di cui ti puoi fidare. | 65&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/03-steering-the-model/11-structured-outputs/lesson.ipynb) |
| 12 | [Context engineering: cosa dare al modello](stages/03-steering-the-model/12-context-engineering/README.it.md) | I token a disposizione sono limitati: cosa inserire, in che ordine e cosa lasciare fuori. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/03-steering-the-model/12-context-engineering/lesson.ipynb) |
| 13 | [Costi e latenza degli LLM](stages/03-steering-the-model/13-llm-cost-latency/README.it.md) | Token, caching, routing e batch: come spendere meno senza perdere qualità. | 55&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/03-steering-the-model/13-llm-cost-latency/lesson.ipynb) |

**Progetto: [Estrarre dati affidabili dai documenti](stages/03-steering-the-model/README.it.md).** In input fatture, contratti o referti, in output dati già validati. Se qualcosa non torna, il documento passa a una persona.

### 4. RAG e ricerca nei documenti

Un sistema RAG che trova le informazioni giuste, cita le fonti e sa dire quando non ha la risposta.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 14 | [Chunking: dividere i documenti senza perdere il senso](stages/04-giving-the-model-knowledge/14-chunking/README.it.md) | Parsing, struttura e chunk con il loro contesto: la qualità di un RAG si decide qui. | 65&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/04-giving-the-model-knowledge/14-chunking/lesson.ipynb) |
| 15 | [Hybrid search e reranking](stages/04-giving-the-model-knowledge/15-hybrid-search/README.it.md) | BM25, vettori e un riordino finale: ogni metodo copre i punti deboli dell'altro. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/04-giving-the-model-knowledge/15-hybrid-search/lesson.ipynb) |
| 16 | [Un RAG che cita le fonti e sa dire "non lo so"](stages/04-giving-the-model-knowledge/16-rag-pipeline/README.it.md) | Risposte basate sui documenti, citazioni verificate e astensione quando l'informazione non c'è. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/04-giving-the-model-knowledge/16-rag-pipeline/lesson.ipynb) |
| 17 | [Valutare un sistema RAG](stages/04-giving-the-model-knowledge/17-rag-evaluation/README.it.md) | Recall, MRR e faithfulness: come capire se l'errore sta nella ricerca o nella generazione. | 65&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/04-giving-the-model-knowledge/17-rag-evaluation/lesson.ipynb) |

**Progetto: [Un assistente che risponde su documenti veri](stages/04-giving-the-model-knowledge/README.it.md).** Risponde alle domande con citazioni verificate, usando almeno 200 pagine su un argomento che conosci bene.

### 5. Agenti AI

Da un semplice loop a un sistema completo, con tool, memoria e difese.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 18 | [Come funziona un agente](stages/05-agents-that-act/18-agent-loop/README.it.md) | Osserva, decide, agisce e sa quando fermarsi: un agente completo in un solo file. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/05-agents-that-act/18-agent-loop/lesson.ipynb) |
| 19 | [Progettare i tool per un agente](stages/05-agents-that-act/19-tool-design/README.it.md) | Nomi, schemi ed errori: l'interfaccia di un utente che non può chiederti spiegazioni. | 55&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/05-agents-that-act/19-tool-design/lesson.ipynb) |
| 20 | [Scrivere un server MCP a partire dal protocollo](stages/05-agents-that-act/20-mcp-server/README.it.md) | JSON-RPC, discovery e chiamate senza sessione, secondo la specifica 2026-07-28. | 80&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/05-agents-that-act/20-mcp-server/lesson.ipynb) |
| 21 | [Stato e memoria di un agente](stages/05-agents-that-act/21-agent-state-memory/README.it.md) | Come farlo ripartire dopo un'interruzione e fargli ricordare solo quello che serve. | 70&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/05-agents-that-act/21-agent-state-memory/lesson.ipynb) |
| 22 | [Prompt injection: come difendersi](stages/05-agents-that-act/22-prompt-injection/README.it.md) | Perché i filtri non bastano e come limitare i danni con l'architettura giusta. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/05-agents-that-act/22-prompt-injection/lesson.ipynb) |

**Progetto: [Un agente che chiede conferma prima di agire](stages/05-agents-that-act/README.it.md).** Un agente che porta a termine un task reale attraverso un tuo server MCP e chiede conferma prima di ogni azione irreversibile.

### 6. In produzione

Eval, fine-tuning, serving e monitoraggio di quello che hai costruito.

| | Lezione | Di che cosa parla | Durata | Notebook |
|--:|---|---|--:|---|
| 23 | [Valutare le applicazioni LLM](stages/06-production/23-llm-evals/README.it.md) | Controlli in codice, giudici calibrati e confronti di cui ti puoi fidare. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/06-production/23-llm-evals/lesson.ipynb) |
| 24 | [Fine-tuning con LoRA](stages/06-production/24-lora-finetuning/README.it.md) | Quando ha senso farlo e come riuscirci modificando meno dell'1% dei pesi. | 90&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/06-production/24-lora-finetuning/lesson.ipynb) |
| 25 | [Quantizzazione: gli stessi pesi in meno bit](stages/06-production/25-quantization/README.it.md) | Scale, zero point e calibrazione per avere modelli più piccoli e veloci. | 70&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/06-production/25-quantization/lesson.ipynb) |
| 26 | [Servire un LLM open](stages/06-production/26-llm-serving/README.it.md) | Continuous batching, KV cache e dimensionamento: quanti utenti regge una GPU. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/06-production/26-llm-serving/lesson.ipynb) |
| 27 | [Monitorare un sistema LLM in produzione](stages/06-production/27-llm-observability/README.it.md) | Trace, segnali di qualità e alert: sapere cosa è successo e perché. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/06-production/27-llm-observability/lesson.ipynb) |

**Progetto: [Progetto finale: un prodotto AI con utenti veri](stages/06-production/README.it.md).** Fai usare l'assistente o l'agente a utenti veri per due settimane, con eval, trace e un piano di rollback.

## Gli altri percorsi

- **[ML Engineer from scratch](https://github.com/ggbifulco/ml-engineer-from-scratch)**: Modelli che funzionano anche fuori dal notebook
- **[Computer Vision Engineer from scratch](https://github.com/ggbifulco/computer-vision-engineer-from-scratch)**: Dai pixel a una telecamera che capisce quello che vede

Alcune lezioni fanno parte di più percorsi: se ne hai già completata una, puoi saltarla.

## Come contribuire

Hai trovato un errore o una frase poco chiara? [Apri una issue](https://github.com/ggbifulco/ai-engineer-from-scratch/issues/new/choose) oppure leggi [CONTRIBUTING](CONTRIBUTING.md). Se il corso ti è utile, lascia una stella alla repo: aiuta altre persone a trovarlo.

## Autore e crediti

Scritto da **Giuseppe Gerardo Bifulco**: [Future Intelligence](https://futureintelligence.space), [LinkedIn](https://www.linkedin.com/in/ggbifulco/).

L'idea di scrivere tutto da zero prima di usare i framework è ispirata ad [AI Engineering from Scratch](https://github.com/rohitg00/ai-engineering-from-scratch) di Rohit Ghumare (MIT). Le lezioni, il codice e gli esercizi di questo corso sono originali.

## Licenza

Codice: [MIT](LICENSE). Testi e immagini: [CC BY 4.0](LICENSE-CONTENT.md).
