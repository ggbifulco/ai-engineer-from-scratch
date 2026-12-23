[AI Engineer from scratch](../../../README.it.md) / [In produzione](../README.it.md)

# Fine-tuning con LoRA

Quando ha senso farlo e come riuscirci modificando meno dell'1% dei pesi.

[English](README.md) · Italiano &nbsp;|&nbsp; 90 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/06-production/24-lora-finetuning/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/lora-finetuning)

## A cosa serve

Il fine-tuning è spesso la prima idea che viene in mente, ma dovrebbe essere la terza, dopo un prompt curato e il retrieval. È la scelta giusta quando vuoi un **comportamento** costante che con le istruzioni non riesci a ottenere, oppure quando un modello piccolo e specializzato può sostituirne uno grande a una frazione del costo.

## Come funziona

Aggiornare tutti i pesi di un modello grande richiede molta memoria e rischia di fargli dimenticare quello che sapeva. **LoRA** congela i pesi originali `W` e impara una correzione di rango basso: `W + (α/r) · B·A`, dove `A` e `B` sono due matrici strette. Una matrice 4096×4096 ha 16,7 milioni di parametri; con rango 8 ne addestri circa 65 mila.

**QLoRA** fa un passo in più: tiene i pesi congelati a 4 bit e addestra solo gli adapter in precisione normale. Alla fine puoi fondere la correzione nei pesi oppure tenerla separata, per esempio caricando un adapter diverso per ogni cliente.

## Scriviamo il codice

Implementiamo LoRA da zero su una piccola rete: prima la addestriamo su un task, poi la adattiamo a uno nuovo modificando pochi parametri.

```python
import copy, torch
from torch import nn
torch.manual_seed(0)

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=4, alpha=8):
        super().__init__()
        self.base = base
        for p in base.parameters(): p.requires_grad = False
        self.A = nn.Parameter(torch.randn(r, base.in_features) / r ** 0.5)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))    # zero: start as the original
        self.scale = alpha / r
    def forward(self, x): return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale
    def merge(self):
        out = copy.deepcopy(self.base)
        out.weight.data += self.scale * self.B @ self.A
        return out

def fit(model, X, y, steps, lr):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    for _ in range(steps):
        opt.zero_grad(); loss = nn.functional.mse_loss(model(X), y); loss.backward(); opt.step()
    return sum(p.numel() for p in params)

X = torch.randn(2000, 16); w = torch.randn(16, 1)
task_a = torch.sin(X @ w)
task_b = torch.sin(X @ w + 0.5 * X[:, :1])                  # a related, shifted task

base = nn.Sequential(nn.Linear(16, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 1))
full = fit(base, X, task_a, 1500, 3e-3)
mse = lambda m: nn.functional.mse_loss(m(X), task_b).item()

lora = copy.deepcopy(base)
for i in (0, 2, 4): lora[i] = LoRALinear(lora[i])
assert torch.allclose(lora(X), base(X))                     # untouched before training
before = mse(lora)
trained = fit(lora, X, task_b, 1500, 3e-3)
merged = nn.Sequential(*[m.merge() if isinstance(m, LoRALinear) else m for m in lora])
assert torch.allclose(merged(X), lora(X), atol=1e-4)
print(f"trainable: {trained} of {full} ({trained / full:.1%})")
print(f"error on the new task: {before:.4f} -> {mse(lora):.4f}")
```

Su una rete così piccola la quota di parametri addestrati è ancora significativa. Su un LLM, dove le matrici sono enormi, scende sotto l'uno per cento.

Per eseguirlo: `python learn.py run 24`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
trainable: 2116 of 18817 (11.2%)
error on the new task: 0.1201 -> 0.0124
```

## In produzione

La qualità dei dati conta più degli iperparametri: 500 esempi rivisti a mano valgono più di 20.000 generati e mai letti. Usa **lo stesso chat template** nel training e in produzione. Valuta sia il nuovo task sia un campione di quelli vecchi, per accorgerti se il modello ha dimenticato qualcosa. Se invece vuoi insegnargli delle preferenze ("questa risposta è meglio di quest'altra"), il passo successivo è DPO.

## Errori tipici

- **Loss calcolata anche sul prompt.** Il modello impara a imitare le domande. I token dell'utente vanno mascherati.
- **Dati senza il token di fine sequenza.** Il modello non smette più di scrivere.
- **Nessun confronto con il modello base e un buon prompt.** Dopo due settimane di lavoro scopri che sarebbe bastato quello.

## Esercizio: Aggiungere LoRA a qualsiasi modello

Fai quello che fanno le librerie PEFT: scorri i layer di un modello, sostituisci quelli lineari che ti interessano, congela tutto il resto e salva solo gli adapter. Prepara poi le etichette in modo che il modello impari la **risposta** e non il prompt.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 24
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Fai il fine-tuning di un piccolo modello open su un task di classificazione o riscrittura, con almeno 300 esempi. **Hai finito quando** hai confrontato qualità e costo di tre soluzioni (modello base con prompt, modello dopo il fine-tuning, modello grande) e sai dire quale useresti e perché.

## Mettiti alla prova

**1. Il modello deve conoscere prezzi che cambiano ogni giorno. Cosa usi?**

- **A.** Un fine-tuning ogni notte
- **B.** Il retrieval o una tool call
- **C.** Un prompt più lungo con tutti i prezzi di sempre

<details>
<summary>Risposta</summary>

**B.** Il fine-tuning insegna un comportamento. I dati che cambiano vanno letti al momento.

</details>

**2. Perché in LoRA la matrice B viene inizializzata a zero?**

- **A.** Perché all'inizio il modello resti identico all'originale
- **B.** Per risparmiare memoria
- **C.** Per un errore rimasto nel tempo

<details>
<summary>Risposta</summary>

**A.** Con B·A = 0 il training parte da un comportamento già noto.

</details>

## Per approfondire

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
- [Hugging Face PEFT](https://huggingface.co/docs/peft)

---

[← 23. Valutare le applicazioni LLM](../23-llm-evals/README.it.md) &nbsp;·&nbsp; [25. Quantizzazione: gli stessi pesi in meno bit →](../25-quantization/README.it.md)
