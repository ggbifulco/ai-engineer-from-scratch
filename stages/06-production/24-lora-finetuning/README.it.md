[AI Engineer from scratch](../../../README.it.md) / [Produzione](../README.it.md)

# Fine-tuning con LoRA

Quando addestrare ha senso, e come farlo toccando meno dell'1% dei pesi.

[English](README.md) · Italiano &nbsp;|&nbsp; 90 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/06-production/24-lora-finetuning/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/lora-finetuning)

## Perché ti serve

Il fine-tuning è spesso la prima idea e dovrebbe essere la terza. Prima vengono un prompt curato e il retrieval. Diventa la scelta giusta quando vuoi un **comportamento** costante che le istruzioni non ottengono, oppure quando un modello piccolo specializzato può sostituirne uno grande a una frazione del costo.

## Come funziona

Addestrare tutti i pesi di un modello grande richiede molta memoria e rischia di fargli dimenticare ciò che sapeva. **LoRA** congela i pesi originali `W` e impara una correzione di basso rango: `W + (α/r) · B·A`, con `A` e `B` sottili. Una matrice 4096×4096 ha 16,7 milioni di parametri; con rango 8 ne addestri 65 mila.

**QLoRA** va oltre: tiene i pesi congelati a 4 bit e addestra solo gli adattatori in precisione normale. Alla fine puoi fondere la correzione nei pesi oppure tenerla separata e caricarne una per cliente.

## Costruiscilo

LoRA da zero su una piccola rete: la addestriamo su un compito, poi la adattiamo a uno nuovo toccando pochi parametri.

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

Su una rete così piccola la quota addestrata è ancora visibile. Su un LLM, dove le matrici sono enormi, scende sotto l'uno per cento.

Eseguilo: `python learn.py run 24`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
trainable: 2116 of 18817 (11.2%)
error on the new task: 0.1201 -> 0.0124
```

## In produzione

La qualità dei dati conta più degli iperparametri: 500 esempi rivisti a mano battono 20.000 generati e mai letti. Usa **lo stesso template di chat** in addestramento e in produzione. Valuta due cose: il compito nuovo e un campione di quelli vecchi, per accorgerti di ciò che il modello ha dimenticato. Per insegnare preferenze ("questa risposta è meglio di quella") il passo successivo è DPO.

## Dove si rompe

- **Loss calcolata anche sul prompt.** Il modello impara a imitare le domande. Maschera i token dell'utente.
- **Token di fine sequenza assente nei dati.** Il modello non smette più di scrivere.
- **Nessun confronto con il modello base e un buon prompt.** Scopri dopo due settimane che bastava quello.

## Esercizio: Inserire LoRA in qualunque modello

Fai ciò che fanno le librerie PEFT: percorri un modello, sostituisci i layer lineari scelti, congela tutto il resto e salva solo gli adattatori. E costruisci le etichette in modo che il modello impari la **risposta**, non il prompt.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 24
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Adatta un modello open piccolo a un compito di classificazione o riscrittura con almeno 300 esempi. **È fatto quando** confronti tre colonne (base con prompt, fine-tuned, modello grande) su qualità e costo e scrivi quale useresti e perché.

## Controlla di aver capito

**1. Il modello deve conoscere i prezzi aggiornati ogni giorno. Cosa usi?**

- **A.** Fine-tuning notturno
- **B.** Retrieval o una chiamata a strumento
- **C.** Un prompt più lungo con tutti i prezzi di sempre

<details>
<summary>Risposta</summary>

**B.** Il fine-tuning insegna comportamenti; i fatti che cambiano vanno letti al momento.

</details>

**2. Perché in LoRA la matrice B parte da zero?**

- **A.** Perché all'inizio il modello resti identico all'originale
- **B.** Per risparmiare memoria
- **C.** Per errore storico

<details>
<summary>Risposta</summary>

**A.** B·A = 0: l'addestramento parte dal comportamento noto.

</details>

## Per approfondire

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
- [Hugging Face PEFT](https://huggingface.co/docs/peft)

---

[← 23. Valutare applicazioni LLM](../23-llm-evals/README.it.md) &nbsp;·&nbsp; [25. Quantizzazione: gli stessi pesi in meno bit →](../25-quantization/README.it.md)
