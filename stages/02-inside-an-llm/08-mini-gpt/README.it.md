[AI Engineer from scratch](../../../README.it.md) / [Come funziona un LLM](../README.it.md)

# Addestra un piccolo GPT

Un transformer generativo completo in circa 60 righe, dai singoli caratteri alle frasi.

[English](README.md) · Italiano &nbsp;|&nbsp; 120 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/02-inside-an-llm/08-mini-gpt/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/mini-gpt)

## A cosa serve

Se usi gli LLM senza averne mai visto uno da dentro, fai fatica a distinguere quello che fa il modello da quello che fa il prodotto che gli sta intorno. Un GPT minuscolo ha la stessa struttura di uno enorme: cambiano i dati, le dimensioni e tutto il lavoro di rifinitura.

## Come funziona

Un GPT è una serie di blocchi identici messi in fila. Ogni blocco ha due parti: l'**attention**, che fa passare informazioni da una posizione all'altra, e una **rete feed-forward**, che elabora ogni posizione per conto suo. Prima di ciascuna c'è una normalizzazione e intorno a ciascuna una residual connection.

In input gli ID dei token diventano vettori, a cui si aggiunge la posizione. In output un layer lineare assegna un punteggio a ogni voce del vocabolario. La loss è la solita cross-entropy, calcolata sul testo spostato di una posizione.

## Scriviamo il codice

Usiamo un linguaggio artificiale molto semplice, in cui ogni oggetto ha il suo colore. In un minuto di CPU possiamo verificare che il modello abbia davvero imparato la regola.

```python
import torch, random
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0); random.seed(0)

facts = {"sky": "blue", "grass": "green", "snow": "white", "coal": "black"}
text = "".join(f"the {o} is {c}.\n" for o, c in random.choices(list(facts.items()), k=3000))
chars = sorted(set(text)); stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text])
T, D = 48, 64                                       # context length, model width

class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h, self.qkv, self.out = heads, nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = (t.view(B, N, self.h, -1).transpose(1, 2) for t in self.qkv(self.n1(x)).chunk(3, -1))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(a.transpose(1, 2).reshape(B, N, C))
        return x + self.mlp(self.n2(x))

class GPT(nn.Module):
    def __init__(self, vocab, layers=2, heads=4):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, D), nn.Embedding(T, D)
        self.blocks = nn.Sequential(*[Block(D, heads) for _ in range(layers)])
        self.norm, self.head = nn.LayerNorm(D), nn.Linear(D, vocab, bias=False)

    def forward(self, ids):
        x = self.tok(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))
        return self.head(self.norm(self.blocks(x)))

    @torch.inference_mode()
    def generate(self, prompt, n):
        ids = torch.tensor([[stoi[c] for c in prompt]])
        for _ in range(n):
            ids = torch.cat([ids, self(ids[:, -T:])[:, -1].argmax(-1, keepdim=True)], 1)
        return "".join(chars[i] for i in ids[0])

model = GPT(len(chars))
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
for step in range(301):
    i = torch.randint(0, len(data) - T - 1, (32,)).tolist()
    x = torch.stack([data[j:j + T] for j in i])
    y = torch.stack([data[j + 1:j + T + 1] for j in i])     # same text, shifted by one
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 100 == 0: print(step, round(loss.item(), 3))

for obj in facts:
    print(repr(model.generate(f"the {obj} is ", 6)))
```

La loss non arriva a zero perché l'oggetto con cui inizia la frase successiva è davvero casuale. Quello che resta è l'entropia dei dati, non un difetto del modello.

Per eseguirlo: `python learn.py run 8`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
0 3.087
100 0.124
200 0.11
300 0.103
'the sky is blue.\n'
'the grass is green.'
'the snow is white.'
'the coal is black.'
```

## In produzione

Per passare da un modello così a un assistente servono tre fasi: il **pre-training** su enormi quantità di testo, l'**instruction tuning** su esempi di richieste e risposte, l'**allineamento** basato su preferenze umane o reward verificabili. Le architetture recenti cambiano alcuni dettagli (RMSNorm, RoPE, SwiGLU, mixture of experts), ma lo scheletro è quello che hai appena scritto.

## Errori tipici

- **Target non spostati.** Se `y` è uguale a `x`, la loss va a zero in pochi step e il modello si limita a ripetere l'ultimo carattere.
- **Contesto superato.** Oltre `T` posizioni gli embedding posizionali non esistono, quindi bisogna tagliare, come fa `ids[:, -T:]`.
- **Guardare solo la loss di training.** Un modello che impara tutto a memoria ha una loss bellissima. Tieni sempre da parte del testo che non ha mai visto.

## Esercizio: Target, padding e una loss corretta

Quando un GPT scritto da zero "impara troppo in fretta", quasi sempre c'è un errore di shift: il modello vede già il token che deve predire. Costruisci i batch, poi una loss che ignori il padding e faccia la media sui token, non sulle sequenze.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 8
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Al posto dei caratteri usa il tuo BPE e addestra il modello sulle opere di un autore di pubblico dominio. **Hai finito quando** la loss di validation scende per almeno metà del training e sai mostrare come cambia il testo generato dopo 500, 2.000 e 5.000 step.

## Mettiti alla prova

**1. Che cosa predice un GPT durante il training?**

- **A.** Solo l'ultimo token della sequenza
- **B.** La classe del documento
- **C.** Il token successivo in ogni posizione, in parallelo

<details>
<summary>Risposta</summary>

**C.** Una sequenza di 1.000 token vale 1.000 esempi in un solo forward.

</details>

**2. A cosa servono le residual connection?**

- **A.** Danno al gradiente una strada diretta attraverso i layer
- **B.** Riducono i parametri
- **C.** Sostituiscono la maschera causale

<details>
<summary>Risposta</summary>

**A.** Ogni blocco aggiunge una correzione invece di riscrivere tutto.

</details>

## Per approfondire

- [Andrej Karpathy: nanoGPT](https://github.com/karpathy/nanoGPT)
- [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY)

---

[← 7. L'attention, un tensore alla volta](../07-attention/README.it.md) &nbsp;·&nbsp; [9. Dalle probabilità al testo: sampling e decoding →](../09-sampling-decoding/README.it.md)
