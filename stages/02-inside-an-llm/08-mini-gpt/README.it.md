[AI Engineer from scratch](../../../README.it.md) / [Dentro un LLM](../README.it.md)

# Addestra un piccolo GPT

Un transformer generativo completo in circa 60 righe, dai caratteri alle frasi.

[English](README.md) · Italiano &nbsp;|&nbsp; 120 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/02-inside-an-llm/08-mini-gpt/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/mini-gpt)

## Perché ti serve

Usare un LLM senza averne mai visto uno nascere lascia una zona d'ombra: non sai distinguere ciò che è nel modello da ciò che è nel prodotto attorno. Un GPT minuscolo ha la stessa struttura di uno enorme. Cambiano i dati, la scala e il lavoro di rifinitura.

## Come funziona

Un GPT è una pila di blocchi identici. Ogni blocco fa due cose: **attenzione**, per scambiare informazioni tra le posizioni, e una **rete feed-forward**, per elaborare ogni posizione da sola. Prima di ciascuna c'è una normalizzazione, attorno a ciascuna una connessione residua.

All'ingresso gli identificativi diventano vettori e si aggiunge la posizione. All'uscita un layer lineare produce un punteggio per ogni voce del vocabolario. La loss è la solita cross-entropy, con il testo spostato di uno.

## Costruiscilo

Un linguaggio artificiale semplicissimo ci permette di verificare in un minuto su CPU che il modello abbia imparato la regola: ogni oggetto ha il suo colore.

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

La loss non arriva a zero: quale oggetto apre la frase successiva è davvero casuale. Quel residuo è entropia dei dati, non un difetto del modello.

Eseguilo: `python learn.py run 8`. Sulla CPU di un portatile stampa (i tempi cambiano):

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

Tra questo modello e un assistente ci sono tre passaggi: **pre-training** su enormi quantità di testo, **instruction tuning** su esempi di richieste e risposte, **allineamento** con preferenze umane o ricompense verificabili. Le architetture recenti cambiano dettagli (RMSNorm, RoPE, SwiGLU, esperti multipli) ma lo scheletro resta quello che hai appena scritto.

## Dove si rompe

- **Bersagli non spostati.** Se `y` è uguale a `x`, la loss va a zero in pochi passi e il modello ripete l'ultimo carattere.
- **Contesto superato.** Oltre `T` posizioni gli embedding posizionali non esistono: bisogna tagliare, come fa `ids[:, -T:]`.
- **Giudicare solo dalla loss.** Un modello che memorizza ha una loss splendida. Tieni da parte del testo mai visto.

## Esercizio: Bersagli, padding e una loss onesta

La maggior parte dei primi GPT che "imparano troppo in fretta" ha un errore di scorrimento: il modello vede il token che deve predire. Costruisci i batch, poi una loss che ignori il padding e faccia la media sui token, non sulle sequenze.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 8
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Sostituisci i caratteri con il tuo BPE e addestra il modello sulle opere di un autore di pubblico dominio. **È fatto quando** la loss di validazione scende per almeno metà dell'addestramento e sai mostrare come cambia lo stile generato a 500, 2.000 e 5.000 passi.

## Controlla di aver capito

**1. Cosa predice un GPT durante l'addestramento?**

- **A.** Solo l'ultimo token della sequenza
- **B.** La classe del documento
- **C.** Il token successivo in ogni posizione, in parallelo

<details>
<summary>Risposta</summary>

**C.** Una sequenza di 1.000 token fornisce 1.000 esempi in un solo passaggio.

</details>

**2. A cosa servono le connessioni residue?**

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

[← 7. L'attenzione, un tensore alla volta](../07-attention/README.it.md) &nbsp;·&nbsp; [9. Dalla distribuzione alla frase →](../09-sampling-decoding/README.it.md)
