[AI Engineer from scratch](../../../README.it.md) / [Dentro un LLM](../README.it.md)

# Dalla distribuzione alla frase

Temperatura, top-p e min-p: le manopole che decidono tra monotono e delirante.

[English](README.md) · Italiano &nbsp;|&nbsp; 50 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/02-inside-an-llm/09-sampling-decoding/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/sampling-decoding)

## Perché ti serve

Il modello produce probabilità. Sei tu a decidere come trasformarle in testo, e la stessa rete può sembrare un contabile o un poeta. Copiare `temperature=0.7` da un esempio è una scelta anche quella, solo che non è tua.

## Come funziona

- **Greedy**: prendi sempre il più probabile. Ripetibile, ma su testi lunghi tende a girare in tondo.
- **Temperatura**: dividi i logit per *T*. Sotto 1 la distribuzione si concentra, sopra 1 si appiattisce.
- **Top-k**: tieni solo i *k* migliori. Semplice, ma *k* è fisso anche quando non dovrebbe.
- **Top-p**: tieni il gruppo più piccolo che copre una quota *p* di probabilità.
- **Min-p**: tieni i token la cui probabilità supera una frazione di quella del migliore. Regge meglio alle temperature alte.

L'ordine conta: di solito prima la temperatura, poi il taglio, poi si rinormalizza e si estrae.

## Costruiscilo

Un campionatore completo, provato su una distribuzione sicura e una incerta per vedere come si adatta il numero di candidati.

```python
import numpy as np
rng = np.random.default_rng(0)

def candidates(logits, temperature=1.0, top_k=None, top_p=None, min_p=None):
    z = np.asarray(logits, float) / temperature
    p = np.exp(z - z.max()); p /= p.sum()
    keep = np.ones_like(p, bool)
    order = p.argsort()[::-1]
    if top_k: keep[order[top_k:]] = False
    if top_p:
        before = p[order].cumsum() - p[order]      # mass already covered before each token
        keep[order[before >= top_p]] = False       # the best token always survives
    if min_p: keep &= p >= min_p * p.max()
    p = np.where(keep, p, 0)
    return p / p.sum()

def sample(logits, **kw):
    if kw.get("temperature") == 0: return int(np.argmax(logits))
    p = candidates(logits, **kw)
    return int(rng.choice(len(p), p=p))

sure   = np.log([0.90, 0.05, 0.02, 0.01, 0.01, 0.01])
unsure = np.log([0.22, 0.20, 0.18, 0.15, 0.13, 0.12])
for name, z in {"sure": sure, "unsure": unsure}.items():
    row = {k: int((candidates(z, **v) > 0).sum()) for k, v in
           {"top_k=3": dict(top_k=3), "top_p=.9": dict(top_p=.9), "min_p=.2": dict(min_p=.2)}.items()}
    print(f"{name:7s} surviving tokens {row}")

for t in (0.3, 1.0, 2.0):
    draws = [sample(sure, temperature=t) for _ in range(2000)]
    print(f"T={t}: best token chosen {np.mean(np.array(draws) == 0):.0%} of the time")
```

Eseguilo: `python learn.py run 9`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
sure    surviving tokens {'top_k=3': 3, 'top_p=.9': 1, 'min_p=.2': 1}
unsure  surviving tokens {'top_k=3': 3, 'top_p=.9': 6, 'min_p=.2': 6}
T=0.3: best token chosen 100% of the time
T=1.0: best token chosen 91% of the time
T=2.0: best token chosen 58% of the time
```

## In produzione

Punto di partenza: temperatura 0 per estrazione e classificazione, valori medi per la conversazione, più alti solo per generare idee da filtrare dopo. Cambia una manopola per volta: temperatura e top-p insieme si pestano i piedi. Alcuni modelli recenti di ragionamento limitano o ignorano questi parametri: controlla la documentazione del tuo.

## Dove si rompe

- **Temperatura 0 non garantisce identità.** Batch diversi e aritmetica in virgola mobile possono cambiare un token, e da lì tutto il resto.
- **Usare la temperatura contro le allucinazioni.** Un modello che non sa la risposta sbaglia con più sicurezza, non di meno.
- **Penalità di ripetizione su JSON o codice.** Puniscono parentesi e virgolette, che devono ripetersi.

## Esercizio: Penalità di ripetizione e beam search

La decodifica greedy resta incastrata nei cicli e perde frasi migliori che iniziano con una parola appena peggiore. Risolvi il primo problema con una penalità di ripetizione, il secondo con la beam search. Attenzione al segno: dividere un logit negativo lo rende **più** probabile.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 9
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Collega il campionatore al tuo mini GPT, o a un modello open. Genera 20 testi per ciascuna di quattro configurazioni. **È fatto quando** misuri ripetizioni e varietà (frazione di trigrammi unici) e scegli una configurazione motivandola con quei numeri.

## Controlla di aver capito

**1. Devi estrarre la data da una fattura. Che impostazione scegli?**

- **A.** Temperatura 1,2
- **B.** Temperatura bassa o decodifica greedy
- **C.** Top-p 0,99 e temperatura 1

<details>
<summary>Risposta</summary>

**B.** C'è una sola risposta giusta: la varietà è solo rumore.

</details>

**2. Top-p con p = 0,9 conserva…**

- **A.** i 9 token migliori
- **B.** i token con probabilità sopra 0,9
- **C.** il gruppo minimo di token che copre il 90% della probabilità

<details>
<summary>Risposta</summary>

**C.** Il numero di candidati si adatta: pochi quando il modello è sicuro, molti quando esita.

</details>

## Per approfondire

- [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751)
- [Hugging Face: Generation strategies](https://huggingface.co/docs/transformers/generation_strategies)

---

[← 8. Addestra un piccolo GPT](../08-mini-gpt/README.it.md) &nbsp;·&nbsp; [10. Il prompt come contratto →](../../03-steering-the-model/10-prompt-contracts/README.it.md)
