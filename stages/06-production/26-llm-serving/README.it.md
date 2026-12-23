[AI Engineer from scratch](../../../README.it.md) / [In produzione](../README.it.md)

# Servire un LLM open

Continuous batching, KV cache e dimensionamento: quanti utenti regge una GPU.

[English](README.md) · Italiano &nbsp;|&nbsp; 75 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/06-production/26-llm-serving/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/llm-serving)

## A cosa serve

Ospitare un modello in proprio ha senso se hai esigenze di riservatezza, volumi alti e costanti oppure un modello con il tuo fine-tuning. Non ha senso per risparmiare con poco traffico, perché una GPU accesa costa anche di notte. Prima di decidere bisogna fare due conti: quanta memoria serve e quanti token al secondo.

## Come funziona

La generazione ha due fasi. Il **prefill** legge tutto il prompt in una volta ed è limitato dalla potenza di calcolo. Il **decode** produce un token alla volta ed è limitato dalla banda di memoria. Per questo si usano due metriche: il time to first token e il tempo tra un token e il successivo.

La memoria si divide tra pesi e KV cache. Per ogni token la cache occupa `2 × layer × kv_heads × head_dim × byte`. I server moderni la gestiscono a pagine, riutilizzano i prefissi in comune e usano il **continuous batching**: a ogni step le richieste finite escono e ne entrano di nuove.

## Scriviamo il codice

Prima calcoliamo la memoria, poi confrontiamo con una simulazione il batching statico e quello continuo.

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

Per eseguirlo: `python learn.py run 26`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
16-bit weights 16.0 GB, KV per request 0.52 GB -> about 10 concurrent requests
 4-bit weights  4.0 GB, KV per request 0.52 GB -> about 33 concurrent requests
static      5200 steps, slots busy 30%
continuous  1720 steps, slots busy 90%
```

## In produzione

La scelta più comune è vLLM o un server equivalente, che espone un'API compatibile con quella di OpenAI e le metriche Prometheus su `/metrics`:

```bash
vllm serve <model-id> --max-model-len 8192
```

Fai i load test con lunghezze **realistiche** e aumenta le richieste finché il time to first token supera il tuo obiettivo: quello è il limite pratico. Metti un tetto alla lunghezza massima, usa una coda che rifiuti le richieste in eccesso in modo esplicito e tieni un provider di riserva. Prima di andare in produzione controlla la licenza del modello.

## Errori tipici

- **Fare i test con prompt di dieci parole.** In produzione ne hanno tremila e la capacità crolla.
- **Autoscaling basato sull'utilizzo della GPU.** Sembra piena anche quando non lo è. Usa la lunghezza della coda e la latenza.
- **Cold start.** Per caricare decine di gigabyte ci vogliono minuti: tieni sempre almeno una replica attiva.

## Esercizio: La prefix cache

Se mille richieste hanno lo stesso system prompt, non ha senso ricalcolarlo mille volte. Implementa la prefix cache a blocchi usata dai server di inferenza: un blocco si può riutilizzare solo se è identico anche tutto quello che lo **precede**.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 26
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Metti in piedi un piccolo modello open, anche su una GPU noleggiata per un'ora, e fai un load test. **Hai finito quando** hai il grafico della latenza al variare delle richieste al secondo e il costo per milione di token, confrontato con quello di un'API.

## Mettiti alla prova

**1. Che cosa limita di solito il numero di richieste contemporanee?**

- **A.** La memoria per la KV cache
- **B.** La dimensione del vocabolario
- **C.** La temperatura

<details>
<summary>Risposta</summary>

**A.** Ogni richiesta attiva occupa memoria in proporzione ai suoi token.

</details>

**2. Qual è il vantaggio principale del continuous batching?**

- **A.** Risposte più accurate
- **B.** Appena si libera un posto entra una nuova richiesta, senza aspettare che finisca tutto il batch
- **C.** Meno memoria per ogni richiesta

<details>
<summary>Risposta</summary>

**B.** Le risposte hanno lunghezze molto diverse: se aspetti la più lunga, la GPU resta ferma.

</details>

## Per approfondire

- [vLLM documentation](https://docs.vllm.ai/en/latest/)
- [Efficient Memory Management for LLM Serving with PagedAttention](https://arxiv.org/abs/2309.06180)

---

[← 25. Quantizzazione: gli stessi pesi in meno bit](../25-quantization/README.it.md) &nbsp;·&nbsp; [27. Monitorare un sistema LLM in produzione →](../27-llm-observability/README.it.md)
