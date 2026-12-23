<p align="center">
  <a href="https://futureintelligence.space/academy/paths/ai-engineer"><img src="assets/banner.svg" alt="AI Engineer from scratch" width="100%"></a>
</p>

<p align="center">
  <a href="https://github.com/ggbifulco/ai-engineer-from-scratch/actions/workflows/tests.yml"><img src="https://img.shields.io/github/actions/workflow/status/ggbifulco/ai-engineer-from-scratch/tests.yml?branch=main&style=flat-square&label=tests&labelColor=0a0a0b" alt="tests"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-5b9dff?style=flat-square&labelColor=0a0a0b" alt="Python 3.11+">
  <a href="#licence"><img src="https://img.shields.io/badge/licence-MIT%20%2B%20CC%20BY%204.0-5b9dff?style=flat-square&labelColor=0a0a0b" alt="MIT + CC BY 4.0"></a>
</p>

<p align="center">
  <b>English</b> · <a href="README.it.md">Italiano</a> &nbsp;|&nbsp; <a href="https://futureintelligence.space/academy/paths/ai-engineer">Read it on the site</a> &nbsp;|&nbsp; <a href="#curriculum">Curriculum</a>
</p>

Build a small GPT, then learn to control the big ones: retrieval, agents, evaluation, cost. Every technique starts from scratch in code, then you meet it again in production tools.

- **Build first, then use the tool.** Each technique starts as short, readable Python. Then you see how it is done in production.
- **Every exercise has tests.** You write the functions, the tests tell you whether they hold. All 27 come with a solution.
- **No GPU, no API key.** Every lesson and exercise runs on a laptop.
- **Failures included.** Each lesson says where the technique breaks in real life.

<img src="assets/result.en.svg" alt="Output of a lesson of this course" width="100%">

<sub>Real output of lesson 8. The model is a transformer with two layers, trained on a laptop CPU, and you write every line of it.</sub>

## Get started

To try it without installing anything, [open lesson 1 in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/01-the-foundations-that-matter/01-numpy-vectors/lesson.ipynb). On your computer, with Python 3.11 or later:

```bash
git clone https://github.com/ggbifulco/ai-engineer-from-scratch.git
cd ai-engineer-from-scratch
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python learn.py next
```

## How a lesson works

```text
stages/01-the-foundations-that-matter/01-numpy-vectors/
├── README.md         why it matters, how it works, where it breaks, quiz
├── lesson.py         the code of the lesson, ready to run
├── lesson.ipynb      the same lesson as a notebook
├── exercise.py       your turn: signatures and instructions
├── test_exercise.py  tells you whether it works
└── solution.py       for afterwards
```

| Command | What it does |
|---|---|
| `python learn.py` | Shows your progress |
| `python learn.py next` | Tells you what to do next |
| `python learn.py run 5` | Runs the code of lesson 5 |
| `python learn.py check 5` | Tests your exercise 5 and ticks it off when it passes |
| `pytest --solution` | Tests all the solutions |

## Curriculum

<img src="assets/roadmap.en.svg" alt="The six stages of the course" width="100%">

About 33 hours of lessons and 96 of projects. What you need to know first: basic Python.

### 1. The foundations that matter

Only the maths you will use: arrays, gradients, probability, a neural network built by hand.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 1 | [Thinking in vectors with NumPy](stages/01-the-foundations-that-matter/01-numpy-vectors/README.md) | Shapes, broadcasting and vectorised operations: the grammar everything else is written in. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/01-the-foundations-that-matter/01-numpy-vectors/lesson.ipynb) |
| 2 | [Probability for people who train models](stages/01-the-foundations-that-matter/02-probability-for-ml/README.md) | Likelihood, entropy and cross-entropy: where the losses you use every day come from. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/01-the-foundations-that-matter/02-probability-for-ml/lesson.ipynb) |
| 3 | [Gradients and autodiff from scratch](stages/01-the-foundations-that-matter/03-gradients-autodiff/README.md) | An automatic differentiation engine in 50 lines: the same principle as PyTorch. | 100&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/01-the-foundations-that-matter/03-gradients-autodiff/lesson.ipynb) |
| 4 | [A complete neural network in NumPy](stages/01-the-foundations-that-matter/04-neural-network/README.md) | Forward pass, backprop and training on non-linear data, without a framework. | 100&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/01-the-foundations-that-matter/04-neural-network/lesson.ipynb) |

**Project: [Digit recogniser without a framework](stages/01-the-foundations-that-matter/README.md).** A page where you draw a digit and your network, written in NumPy alone, says which one it is and how sure it is.

### 2. Inside an LLM

Open the box: tokens, embeddings, attention, training and generation.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 5 | [Tokenization: build a BPE](stages/02-inside-an-llm/05-tokenization-bpe/README.md) | How text becomes numbers, and why Italian costs more than English. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/02-inside-an-llm/05-tokenization-bpe/lesson.ipynb) |
| 6 | [Embeddings: meaning as position](stages/02-inside-an-llm/06-embeddings/README.md) | From context to vectors, from similarity to semantic search. | 80&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/02-inside-an-llm/06-embeddings/lesson.ipynb) |
| 7 | [Attention, one tensor at a time](stages/02-inside-an-llm/07-attention/README.md) | Query, key, value, causal mask and multiple heads: the heart of every transformer. | 100&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/02-inside-an-llm/07-attention/lesson.ipynb) |
| 8 | [Train a small GPT](stages/02-inside-an-llm/08-mini-gpt/README.md) | A complete generative transformer in about 60 lines, from characters to sentences. | 120&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/02-inside-an-llm/08-mini-gpt/lesson.ipynb) |
| 9 | [From distribution to sentence](stages/02-inside-an-llm/09-sampling-decoding/README.md) | Temperature, top-p and min-p: the knobs between monotonous and unhinged. | 50&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/02-inside-an-llm/09-sampling-decoding/lesson.ipynb) |

**Project: [Your own language model](stages/02-inside-an-llm/README.md).** Tokenizer, model and generation written by you, trained on a corpus of your choice and published with a demo.

### 3. Steering the model

Get repeatable results from a model you did not train.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 10 | [The prompt as a contract](stages/03-steering-the-model/10-prompt-contracts/README.md) | Specs, examples and edge cases: writing instructions you can test. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/03-steering-the-model/10-prompt-contracts/lesson.ipynb) |
| 11 | [Structured outputs that do not break](stages/03-steering-the-model/11-structured-outputs/README.md) | Schema, validation and repair: from free text to data you can trust. | 65&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/03-steering-the-model/11-structured-outputs/lesson.ipynb) |
| 12 | [Engineering the context](stages/03-steering-the-model/12-context-engineering/README.md) | A finite token budget: what goes in, in which order, and what stays out. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/03-steering-the-model/12-context-engineering/lesson.ipynb) |
| 13 | [Cost and latency: do the maths first](stages/03-steering-the-model/13-llm-cost-latency/README.md) | Tokens, caching, routing and batching: spend less without losing quality. | 55&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/03-steering-the-model/13-llm-cost-latency/lesson.ipynb) |

**Project: [Reliable document extractor](stages/03-steering-the-model/README.md).** Invoices, contracts or reports in, validated data out. Whatever does not add up goes to review.

### 4. Giving the model knowledge

A RAG system that finds, cites and knows when to stay quiet.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 14 | [Splitting documents without splitting meaning](stages/04-giving-the-model-knowledge/14-chunking/README.md) | Parsing, structure and chunks with context: RAG quality is decided here. | 65&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/04-giving-the-model-knowledge/14-chunking/lesson.ipynb) |
| 15 | [Hybrid search and reranking](stages/04-giving-the-model-knowledge/15-hybrid-search/README.md) | BM25 plus vectors plus a final re-ordering: each covers the other's blind spots. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/04-giving-the-model-knowledge/15-hybrid-search/lesson.ipynb) |
| 16 | [RAG with citations and the nerve to say 'I don't know'](stages/04-giving-the-model-knowledge/16-rag-pipeline/README.md) | Grounded generation, verified citations and abstention. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/04-giving-the-model-knowledge/16-rag-pipeline/lesson.ipynb) |
| 17 | [Measuring a RAG system](stages/04-giving-the-model-knowledge/17-rag-evaluation/README.md) | Recall, MRR and faithfulness: telling search failures from generation failures. | 65&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/04-giving-the-model-knowledge/17-rag-evaluation/lesson.ipynb) |

**Project: [Assistant over real documents](stages/04-giving-the-model-knowledge/README.md).** Questions and answers with verified quotes over at least 200 pages from a domain you know.

### 5. Agents that act

From the basic loop to a system with tools, state and defences.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 18 | [The agent loop](stages/05-agents-that-act/18-agent-loop/README.md) | Observe, decide, act, stop: a complete agent in one file. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/05-agents-that-act/18-agent-loop/lesson.ipynb) |
| 19 | [Designing tools for a model](stages/05-agents-that-act/19-tool-design/README.md) | Names, schemas and errors: the user interface of someone who cannot ask for help. | 55&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/05-agents-that-act/19-tool-design/lesson.ipynb) |
| 20 | [An MCP server from the protocol up](stages/05-agents-that-act/20-mcp-server/README.md) | JSON-RPC, discovery and sessionless calls, following the 2026-07-28 spec. | 80&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/05-agents-that-act/20-mcp-server/lesson.ipynb) |
| 21 | [State, memory and resuming](stages/05-agents-that-act/21-agent-state-memory/README.md) | Agents that survive a restart and remember only what matters. | 70&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/05-agents-that-act/21-agent-state-memory/lesson.ipynb) |
| 22 | [Prompt injection: defence by design](stages/05-agents-that-act/22-prompt-injection/README.md) | Why filters are not enough and how architecture limits the damage. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/05-agents-that-act/22-prompt-injection/lesson.ipynb) |

**Project: [Working agent with human approval](stages/05-agents-that-act/README.md).** An agent that performs a real task through your own MCP server and asks before any irreversible action.

### 6. Production

Measure, adapt, serve and keep an eye on what you built.

| | Lesson | What it covers | Time | Notebook |
|--:|---|---|--:|---|
| 23 | [Evaluating LLM applications](stages/06-production/23-llm-evals/README.md) | Code checks, calibrated judges and comparisons that hold up. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/06-production/23-llm-evals/lesson.ipynb) |
| 24 | [Fine-tuning with LoRA](stages/06-production/24-lora-finetuning/README.md) | When training makes sense, and how to do it touching under 1% of the weights. | 90&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/06-production/24-lora-finetuning/lesson.ipynb) |
| 25 | [Quantization: the same weights in fewer bits](stages/06-production/25-quantization/README.md) | Scales, zero points and calibration for smaller, faster models. | 70&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/06-production/25-quantization/lesson.ipynb) |
| 26 | [Serving an open LLM](stages/06-production/26-llm-serving/README.md) | Continuous batching, KV cache and sizing: how many users one GPU can hold. | 75&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/06-production/26-llm-serving/lesson.ipynb) |
| 27 | [Observing an LLM system in production](stages/06-production/27-llm-observability/README.md) | Traces, quality signals and alerts: knowing what happened and why. | 60&nbsp;min | [Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/06-production/27-llm-observability/lesson.ipynb) |

**Project: [Final project: an AI product in operation](stages/06-production/README.md).** Put the assistant or the agent in front of real users for two weeks, with evaluations, traces and a way back.

## The other paths

- **[ML Engineer from scratch](https://github.com/ggbifulco/ml-engineer-from-scratch)**: Models that hold up outside the notebook
- **[Computer Vision Engineer from scratch](https://github.com/ggbifulco/computer-vision-engineer-from-scratch)**: From the pixel to a camera that understands

Some lessons are shared between paths: if you have already done one, skip it.

## Contributing

Found a mistake or an unclear sentence? [Open an issue](https://github.com/ggbifulco/ai-engineer-from-scratch/issues/new/choose) or read [CONTRIBUTING](CONTRIBUTING.md). If the course is useful to you, a star helps other people find it.

## Author and credits

Written by **Giuseppe Gerardo Bifulco**: [Future Intelligence](https://futureintelligence.space), [LinkedIn](https://www.linkedin.com/in/ggbifulco/).

The build-first approach is inspired by [AI Engineering from Scratch](https://github.com/rohitg00/ai-engineering-from-scratch) by Rohit Ghumare (MIT). The lessons, code and exercises here were written anew.

## Licence

Code: [MIT](LICENSE). Texts and images: [CC BY 4.0](LICENSE-CONTENT.md).
