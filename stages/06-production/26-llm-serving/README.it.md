[AI Engineer from scratch](../../../README.it.md) / [Produzione](../README.it.md)

# Servire un LLM open

Batching continuo, KV cache e dimensionamento: quanti utenti regge una GPU.

[English](README.md) · Italiano &nbsp;|&nbsp; 75 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/06-production/26-llm-serving/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/llm-serving)

## Perché ti serve

Ospitare un modello in proprio ha senso per riservatezza, volumi alti e costanti, o un modello adattato. Non ha senso per risparmiare con poco traffico: una GPU accesa costa anche di notte. Prima di decidere servono due conti: quanta memoria e quanti token al secondo.

## Come funziona

La generazione ha due fasi. Il **prefill** legge il prompt tutto insieme ed è limitato dal calcolo. Il **decode** produce un token alla volta ed è limitato dalla banda di memoria. Per questo si usano due metriche: tempo al primo token e tempo tra un token e l'altro.

La memoria si divide tra pesi e KV cache. Per ogni token la cache occupa `2 × layer × teste_kv × dimensione_testa × byte`. I server moderni la gestiscono a pagine, riutilizzano i prefissi comuni e fanno **batching continuo**: a ogni passo le richieste finite escono e altre entrano.

## Costruiscilo

Prima il conto della memoria, poi una simulazione che confronta batching statico e continuo.

```python
import random
from collections import deque
random.seed(0)

def capacity(gpu_gb, params_b, bits, layers, kv_heads, head_dim, tokens_per_request, kv_bytes=2, usable=0.9):
    weights = params_b * bits / 8                                    # GB
    kv_token = 2 * layers * kv_heads * head_dim * kv_bytes           # bytes per token
    free = gpu_gb * usable - weights
    return weights, kv_token * tokens_per_request / 1e9, int(free * 1e9 / (kv_token * tokens_per_request))

# an illustrative 8B-class model: 32 layers, 8 KV heads of size 128
for bits in (16, 4):
    w, per_req, n = capacity(24, 8, bits, 32, 8, 128, tokens_per_request=4000)
    print(f"{bits:2d}-bit weights {w:4.1f} GB, KV per request {per_req:.2f} GB -> about {n} concurrent requests")

lengths = [random.choice([20, 40, 60, 400]) for _ in range(200)]     # tokens each answer needs

def static(lengths, slots):
    steps = sum(max(lengths[i:i + slots]) for i in range(0, len(lengths), slots))
    return steps, sum(lengths) / (steps * slots)

def continuous(lengths, slots):
    queue, active, steps = deque(lengths), [], 0
    while queue or active:
        while queue and len(active) < slots: active.append(queue.popleft())
        active = [n - 1 for n in active if n > 1]                    # one token each, finished ones leave
        steps += 1
    return steps, sum(lengths) / (steps * slots)

for name, f in {"static": static, "continuous": continuous}.items():
    steps, use = f(lengths, slots=16)
    print(f"{name:10s} {steps:5d} steps, slots busy {use:.0%}")
```

Eseguilo: `python learn.py run 26`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
16-bit weights 16.0 GB, KV per request 0.52 GB -> about 10 concurrent requests
 4-bit weights  4.0 GB, KV per request 0.52 GB -> about 33 concurrent requests
static      5200 steps, slots busy 30%
continuous  1720 steps, slots busy 90%
```

## In produzione

Il percorso tipico è vLLM o un server equivalente, che espone un'API compatibile con quella di OpenAI e metriche Prometheus su `/metrics`:

```bash
vllm serve <model-id> --max-model-len 8192
```

Fai prove di carico con lunghezze **realistiche** e aumenta le richieste finché il tempo al primo token supera il tuo obiettivo: quello è il limite pratico. Limita la lunghezza massima, imposta una coda con rifiuto esplicito e tieni un fornitore di riserva. Prima di pubblicare controlla la licenza del modello.

## Dove si rompe

- **Provare con prompt da dieci parole.** In produzione sono da tremila e la capacità crolla.
- **Autoscaling sull'uso della GPU.** Sembra piena anche quando non lo è. Usa lunghezza della coda e latenza.
- **Avvio a freddo.** Caricare decine di gigabyte richiede minuti: tieni almeno una replica calda.

## Esercizio: La cache dei prefissi

Mille richieste con lo stesso prompt di sistema non dovrebbero ricalcolarlo mille volte. Implementa la cache dei prefissi a blocchi usata dai server di inferenza: un blocco si può riusare solo se è identico anche tutto ciò che lo **precede**.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 26
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Servi un modello open piccolo, anche su GPU a noleggio per un'ora, e fai una prova di carico. **È fatto quando** hai il grafico latenza contro richieste al secondo e il costo per milione di token confrontato con un'API.

## Controlla di aver capito

**1. Cosa limita di solito il numero di richieste contemporanee?**

- **A.** La memoria per la KV cache
- **B.** La dimensione del vocabolario
- **C.** La temperatura

<details>
<summary>Risposta</summary>

**A.** Ogni richiesta attiva occupa spazio proporzionale ai suoi token.

</details>

**2. Vantaggio principale del batching continuo?**

- **A.** Risposte più accurate
- **B.** Un posto libero viene riempito subito, senza aspettare il batch intero
- **C.** Meno memoria per richiesta

<details>
<summary>Risposta</summary>

**B.** Le risposte hanno lunghezze molto diverse: aspettare la più lunga lascia la GPU inattiva.

</details>

## Per approfondire

- [vLLM documentation](https://docs.vllm.ai/en/latest/)
- [Efficient Memory Management for LLM Serving with PagedAttention](https://arxiv.org/abs/2309.06180)

---

[← 25. Quantizzazione: gli stessi pesi in meno bit](../25-quantization/README.it.md) &nbsp;·&nbsp; [27. Osservare un sistema LLM in produzione →](../27-llm-observability/README.it.md)
