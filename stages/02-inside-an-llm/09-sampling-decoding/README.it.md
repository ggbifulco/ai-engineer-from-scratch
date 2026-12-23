[AI Engineer from scratch](../../../README.it.md) / [Come funziona un LLM](../README.it.md)

# Dalle probabilità al testo: sampling e decoding

Temperatura, top-p e min-p: i parametri che decidono se il testo sarà monotono o delirante.

[English](README.md) · Italiano &nbsp;|&nbsp; 50 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/02-inside-an-llm/09-sampling-decoding/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/sampling-decoding)

## A cosa serve

Il modello produce solo probabilità: come trasformarle in testo lo decidi tu, e la stessa rete può sembrare un contabile o un poeta. Anche copiare `temperature=0.7` da un esempio è una scelta, solo che l'ha fatta qualcun altro al posto tuo.

## Come funziona

- **Greedy**: prende sempre il token più probabile. Il risultato è ripetibile, ma nei testi lunghi il modello tende a ripetersi.
- **Temperatura**: divide i logit per *T*. Sotto 1 la distribuzione si concentra sui token più probabili, sopra 1 si appiattisce.
- **Top-k**: tiene solo i *k* token migliori. È semplice, ma *k* resta fisso anche quando non dovrebbe.
- **Top-p**: tiene il gruppo più piccolo di token che copre una quota *p* della probabilità.
- **Min-p**: tiene i token la cui probabilità supera una certa frazione di quella del migliore. Si comporta meglio con temperature alte.

Conta anche l'ordine: di solito si applica prima la temperatura, poi il taglio, infine si rinormalizza e si estrae il token.

## Scriviamo il codice

Scriviamo un sampler completo e lo proviamo su due distribuzioni, una molto netta e una incerta, per vedere come cambia il numero di candidati.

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

Per eseguirlo: `python learn.py run 9`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
sure    surviving tokens {'top_k=3': 3, 'top_p=.9': 1, 'min_p=.2': 1}
unsure  surviving tokens {'top_k=3': 3, 'top_p=.9': 6, 'min_p=.2': 6}
T=0.3: best token chosen 100% of the time
T=1.0: best token chosen 91% of the time
T=2.0: best token chosen 58% of the time
```

## In produzione

Come punto di partenza usa temperatura 0 per estrazione e classificazione, valori medi per la conversazione e valori più alti solo quando vuoi generare idee da filtrare dopo. Modifica un parametro alla volta, perché temperatura e top-p insieme si disturbano a vicenda. Alcuni modelli di reasoning recenti limitano o ignorano questi parametri, quindi controlla la documentazione di quello che usi.

## Errori tipici

- **Temperatura 0 non vuol dire output identico.** Basta un batch diverso o un arrotondamento in virgola mobile per cambiare un token, e da lì cambia tutto il resto.
- **Abbassare la temperatura per eliminare le allucinazioni.** Se il modello non sa la risposta, sbaglia lo stesso, solo con più sicurezza.
- **Repetition penalty su JSON o codice.** Penalizza parentesi e virgolette, che invece devono ripetersi.

## Esercizio: Repetition penalty e beam search

Il greedy decoding resta bloccato nelle ripetizioni e si perde frasi migliori che iniziano con una parola un po' meno probabile. Risolvi il primo problema con una repetition penalty e il secondo con la beam search. Attenzione al segno: se dividi un logit negativo, lo rendi **più** probabile.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 9
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Collega il sampler al tuo mini GPT oppure a un modello open e genera 20 testi per ognuna di quattro configurazioni. **Hai finito quando** hai misurato ripetizioni e varietà (la percentuale di trigrammi unici) e sai motivare con quei numeri la configurazione che hai scelto.

## Mettiti alla prova

**1. Devi estrarre la data da una fattura. Che impostazione scegli?**

- **A.** Temperatura 1,2
- **B.** Temperatura bassa o decoding greedy
- **C.** Top-p 0,99 e temperatura 1

<details>
<summary>Risposta</summary>

**B.** La risposta giusta è una sola, quindi la varietà sarebbe solo rumore.

</details>

**2. Con p = 0,9, il top-p conserva…**

- **A.** i 9 token migliori
- **B.** i token con probabilità superiore a 0,9
- **C.** il gruppo più piccolo di token che copre il 90% della probabilità

<details>
<summary>Risposta</summary>

**C.** Il numero di candidati si adatta: pochi quando il modello è sicuro, tanti quando è incerto.

</details>

## Per approfondire

- [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751)
- [Hugging Face: Generation strategies](https://huggingface.co/docs/transformers/generation_strategies)

---

[← 8. Addestra un piccolo GPT](../08-mini-gpt/README.it.md) &nbsp;·&nbsp; [10. Il prompt come un contratto →](../../03-steering-the-model/10-prompt-contracts/README.it.md)
