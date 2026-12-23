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

Costruisci un piccolo GPT, poi impari a controllare quelli grandi: retrieval, agenti, valutazione, costi. Ogni tecnica nasce da zero in codice, poi la ritrovi negli strumenti di produzione.

- **Prima costruisci, poi usi lo strumento.** Ogni tecnica nasce come Python breve e leggibile. Poi vedi come si fa in produzione.
- **Ogni esercizio ha i test.** Scrivi le funzioni, i test ti dicono se reggono. Tutti e 27 hanno una soluzione.
- **Niente GPU, niente API key.** Lezioni ed esercizi girano tutti su un portatile.
- **Errori compresi.** Ogni lezione dice dove la tecnica si rompe nella realtà.

<img src="assets/result.it.svg" alt="Risultato di una lezione del corso" width="100%">

<sub>Risultato reale della lezione 8. Il modello è un transformer a due layer, addestrato sulla CPU di un portatile, e ne scrivi ogni riga.</sub>

## Inizia

Per provare senza installare nulla, [apri la lezione 1 in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/01-the-foundations-that-matter/01-numpy-vectors/lesson.ipynb). Sul tuo computer, con Python 3.11 o successivo:

```bash
git clone https://github.com/ggbifulco/ai-engineer-from-scratch.git
cd ai-engineer-from-scratch
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python learn.py next
```

## Come funziona una lezione

```text
stages/01-the-foundations-that-matter/01-numpy-vectors/
├── README.it.md      perché serve, come funziona, dove si rompe, quiz
├── lesson.py         il codice della lezione, pronto da eseguire
├── lesson.ipynb      la stessa lezione come notebook
├── exercise.py       tocca a te: firme e istruzioni
├── test_exercise.py  ti dice se funziona
└── solution.py       per dopo
```

| Comando | Cosa fa |
|---|---|
| `python learn.py` | Mostra i tuoi progressi |
| `python learn.py next` | Ti dice cosa fare adesso |
| `python learn.py run 5` | Esegue il codice della lezione 5 |
| `python learn.py check 5` | Verifica il tuo esercizio 5 e lo spunta quando passa |
| `pytest --solution` | Verifica tutte le soluzioni |

## Programma

<img src="assets/roadmap.it.svg" alt="Le sei tappe del corso" width="100%">

Circa 33 ore di lezioni e 96 di progetti. Cosa devi già sapere: Python di base.

### 1. Le fondamenta che contano

Solo la matematica che userai: array, gradienti, probabilità, una rete neurale fatta a mano.

| | Lezione | Di cosa parla | Tempo | Notebook |
|--:|---|---|--:|---|
| 1 | [Pensare in vettori con NumPy](stages/01-the-foundations-that-matter/01-numpy-vectors/README.it.md) | Shape, broadcasting e operazioni vettoriali: la grammatica in cui è scritto tutto il resto. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/01-the-foundations-that-matter/01-numpy-vectors/lesson.ipynb) |
| 2 | [Probabilità per chi addestra modelli](stages/01-the-foundations-that-matter/02-probability-for-ml/README.it.md) | Verosimiglianza, entropia e cross-entropy: da dove vengono le loss che usi ogni giorno. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/01-the-foundations-that-matter/02-probability-for-ml/lesson.ipynb) |
| 3 | [Gradienti e autodiff da zero](stages/01-the-foundations-that-matter/03-gradients-autodiff/README.it.md) | Un motore di derivazione automatica in 50 righe: lo stesso principio di PyTorch. | 100&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/01-the-foundations-that-matter/03-gradients-autodiff/lesson.ipynb) |
| 4 | [Una rete neurale completa in NumPy](stages/01-the-foundations-that-matter/04-neural-network/README.it.md) | Forward, backprop e addestramento su dati non lineari, senza framework. | 100&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/01-the-foundations-that-matter/04-neural-network/lesson.ipynb) |

**Progetto: [Riconoscitore di cifre senza framework](stages/01-the-foundations-that-matter/README.it.md).** Una pagina in cui disegni una cifra e la tua rete, scritta solo in NumPy, dice quale sia e quanto è sicura.

### 2. Dentro un LLM

Aprire la scatola: token, embedding, attenzione, addestramento e generazione.

| | Lezione | Di cosa parla | Tempo | Notebook |
|--:|---|---|--:|---|
| 5 | [Tokenizzazione: costruisci un BPE](stages/02-inside-an-llm/05-tokenization-bpe/README.it.md) | Come il testo diventa numeri, e perché l'italiano costa più dell'inglese. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/02-inside-an-llm/05-tokenization-bpe/lesson.ipynb) |
| 6 | [Embedding: il significato come posizione](stages/02-inside-an-llm/06-embeddings/README.it.md) | Dal contesto ai vettori, dalla similarità alla ricerca semantica. | 80&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/02-inside-an-llm/06-embeddings/lesson.ipynb) |
| 7 | [L'attenzione, un tensore alla volta](stages/02-inside-an-llm/07-attention/README.it.md) | Query, key, value, maschera causale e più teste: il cuore di ogni transformer. | 100&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/02-inside-an-llm/07-attention/lesson.ipynb) |
| 8 | [Addestra un piccolo GPT](stages/02-inside-an-llm/08-mini-gpt/README.it.md) | Un transformer generativo completo in circa 60 righe, dai caratteri alle frasi. | 120&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/02-inside-an-llm/08-mini-gpt/lesson.ipynb) |
| 9 | [Dalla distribuzione alla frase](stages/02-inside-an-llm/09-sampling-decoding/README.it.md) | Temperatura, top-p e min-p: le manopole che decidono tra monotono e delirante. | 50&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/02-inside-an-llm/09-sampling-decoding/lesson.ipynb) |

**Progetto: [Il tuo modello linguistico](stages/02-inside-an-llm/README.it.md).** Tokenizer, modello e generazione scritti da te, addestrati su un corpus italiano a scelta e pubblicati con una demo.

### 3. Governare il modello

Ottenere risultati ripetibili da un modello che non hai addestrato tu.

| | Lezione | Di cosa parla | Tempo | Notebook |
|--:|---|---|--:|---|
| 10 | [Il prompt come contratto](stages/03-steering-the-model/10-prompt-contracts/README.it.md) | Specifiche, esempi e casi limite: scrivere istruzioni che si possono testare. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/03-steering-the-model/10-prompt-contracts/lesson.ipynb) |
| 11 | [Output strutturati che non si rompono](stages/03-steering-the-model/11-structured-outputs/README.it.md) | Schema, validazione e riparazione: dal testo libero a dati di cui fidarsi. | 65&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/03-steering-the-model/11-structured-outputs/lesson.ipynb) |
| 12 | [Progettare il contesto](stages/03-steering-the-model/12-context-engineering/README.it.md) | Un budget finito di token: cosa mettere, in quale ordine, cosa lasciare fuori. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/03-steering-the-model/12-context-engineering/lesson.ipynb) |
| 13 | [Costo e latenza: fare i conti prima](stages/03-steering-the-model/13-llm-cost-latency/README.it.md) | Token, cache, instradamento e batch: ridurre la spesa senza perdere qualità. | 55&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/03-steering-the-model/13-llm-cost-latency/lesson.ipynb) |

**Progetto: [Estrattore di documenti affidabile](stages/03-steering-the-model/README.it.md).** Fatture, contratti o referti in ingresso, dati validati in uscita. Quello che non torna finisce in revisione.

### 4. Dare conoscenza al modello

Un sistema RAG che trova, cita e sa quando tacere.

| | Lezione | Di cosa parla | Tempo | Notebook |
|--:|---|---|--:|---|
| 14 | [Spezzare i documenti senza spezzare il senso](stages/04-giving-the-model-knowledge/14-chunking/README.it.md) | Parsing, struttura e frammenti con contesto: la qualità del RAG si decide qui. | 65&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/04-giving-the-model-knowledge/14-chunking/lesson.ipynb) |
| 15 | [Ricerca ibrida e reranking](stages/04-giving-the-model-knowledge/15-hybrid-search/README.it.md) | BM25 più vettori più un riordino finale: ognuno copre i punti ciechi dell'altro. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/04-giving-the-model-knowledge/15-hybrid-search/lesson.ipynb) |
| 16 | [RAG con citazioni e il coraggio di dire 'non lo so'](stages/04-giving-the-model-knowledge/16-rag-pipeline/README.it.md) | Generazione ancorata alle fonti, citazioni verificate e astensione. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/04-giving-the-model-knowledge/16-rag-pipeline/lesson.ipynb) |
| 17 | [Misurare un sistema RAG](stages/04-giving-the-model-knowledge/17-rag-evaluation/README.it.md) | Recall, MRR e fedeltà: capire se ha sbagliato la ricerca o la generazione. | 65&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/04-giving-the-model-knowledge/17-rag-evaluation/lesson.ipynb) |

**Progetto: [Assistente su documenti veri](stages/04-giving-the-model-knowledge/README.it.md).** Domande e risposte con citazioni verificate su almeno 200 pagine di un dominio che conosci.

### 5. Agenti che agiscono

Dal ciclo base a un sistema con strumenti, stato e difese.

| | Lezione | Di cosa parla | Tempo | Notebook |
|--:|---|---|--:|---|
| 18 | [Il ciclo di un agente](stages/05-agents-that-act/18-agent-loop/README.it.md) | Osserva, decidi, agisci, fermati: un agente completo in un file. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/05-agents-that-act/18-agent-loop/lesson.ipynb) |
| 19 | [Progettare strumenti per un modello](stages/05-agents-that-act/19-tool-design/README.it.md) | Nomi, schemi ed errori: l'interfaccia utente di chi non può chiedere aiuto. | 55&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/05-agents-that-act/19-tool-design/lesson.ipynb) |
| 20 | [Un server MCP dal protocollo in su](stages/05-agents-that-act/20-mcp-server/README.it.md) | JSON-RPC, discovery e chiamate senza sessione, secondo la specifica 2026-07-28. | 80&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/05-agents-that-act/20-mcp-server/lesson.ipynb) |
| 21 | [Stato, memoria e ripresa](stages/05-agents-that-act/21-agent-state-memory/README.it.md) | Agenti che sopravvivono a un riavvio e ricordano solo ciò che serve. | 70&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/05-agents-that-act/21-agent-state-memory/lesson.ipynb) |
| 22 | [Prompt injection: difendersi per progetto](stages/05-agents-that-act/22-prompt-injection/README.it.md) | Perché i filtri non bastano e come limitare i danni con l'architettura. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/05-agents-that-act/22-prompt-injection/lesson.ipynb) |

**Progetto: [Agente operativo con approvazione umana](stages/05-agents-that-act/README.it.md).** Un agente che svolge un compito reale tramite un tuo server MCP e chiede conferma prima di ogni azione irreversibile.

### 6. Produzione

Misurare, adattare, servire e tenere d'occhio ciò che hai costruito.

| | Lezione | Di cosa parla | Tempo | Notebook |
|--:|---|---|--:|---|
| 23 | [Valutare applicazioni LLM](stages/06-production/23-llm-evals/README.it.md) | Controlli in codice, giudici calibrati e confronti che reggono. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/06-production/23-llm-evals/lesson.ipynb) |
| 24 | [Fine-tuning con LoRA](stages/06-production/24-lora-finetuning/README.it.md) | Quando addestrare ha senso, e come farlo toccando meno dell'1% dei pesi. | 90&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/06-production/24-lora-finetuning/lesson.ipynb) |
| 25 | [Quantizzazione: gli stessi pesi in meno bit](stages/06-production/25-quantization/README.it.md) | Scale, zero point e calibrazione per modelli più piccoli e veloci. | 70&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/06-production/25-quantization/lesson.ipynb) |
| 26 | [Servire un LLM open](stages/06-production/26-llm-serving/README.it.md) | Batching continuo, KV cache e dimensionamento: quanti utenti regge una GPU. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/06-production/26-llm-serving/lesson.ipynb) |
| 27 | [Osservare un sistema LLM in produzione](stages/06-production/27-llm-observability/README.it.md) | Tracce, segnali di qualità e allarmi: sapere cosa è successo e perché. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/06-production/27-llm-observability/lesson.ipynb) |

**Progetto: [Progetto finale: un prodotto AI in esercizio](stages/06-production/README.it.md).** Porta l'assistente o l'agente davanti a utenti veri per due settimane, con valutazioni, tracce e un piano di ritorno.

## Gli altri percorsi

- **[ML Engineer from scratch](https://github.com/ggbifulco/ml-engineer-from-scratch)**: Modelli che reggono fuori dal notebook
- **[Computer Vision Engineer from scratch](https://github.com/ggbifulco/computer-vision-engineer-from-scratch)**: Dal pixel alla telecamera che capisce

Alcune lezioni sono comuni a più percorsi: se ne hai già fatta una, saltala.

## Contribuire

Hai trovato un errore o una frase poco chiara? [Apri una segnalazione](https://github.com/ggbifulco/ai-engineer-from-scratch/issues/new/choose) o leggi [CONTRIBUTING](CONTRIBUTING.md). Se il corso ti è utile, una stella aiuta altre persone a trovarlo.

## Autore e crediti

Scritto da **Giuseppe Gerardo Bifulco**: [Future Intelligence](https://futureintelligence.space), [LinkedIn](https://www.linkedin.com/in/ggbifulco/).

L'approccio "prima costruisci" è ispirato ad [AI Engineering from Scratch](https://github.com/rohitg00/ai-engineering-from-scratch) di Rohit Ghumare (MIT). Lezioni, codice ed esercizi qui sono stati scritti da capo.

## Licenza

Codice: [MIT](LICENSE). Testi e immagini: [CC BY 4.0](LICENSE-CONTENT.md).
