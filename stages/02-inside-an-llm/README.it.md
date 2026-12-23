[AI Engineer from scratch](../../README.it.md)

# Modulo 2: Come funziona un LLM

Token, embedding, attention, training e generazione: tutto quello che c'è dentro un modello linguistico.

[English](README.md) · Italiano

## Lezioni

- **5. [Tokenizzazione: scrivi il tuo BPE](05-tokenization-bpe/README.it.md)** (75 min): Come si passa dal testo ai numeri, e perché l'italiano costa più dell'inglese.
- **6. [Embedding: rappresentare il significato con i vettori](06-embeddings/README.it.md)** (80 min): Come si ricavano dal contesto, come si confrontano e come si usano per la ricerca semantica.
- **7. [L'attention, un tensore alla volta](07-attention/README.it.md)** (100 min): Query, key, value, maschera causale e multi-head: il meccanismo al centro di ogni transformer.
- **8. [Addestra un piccolo GPT](08-mini-gpt/README.it.md)** (120 min): Un transformer generativo completo in circa 60 righe, dai singoli caratteri alle frasi.
- **9. [Dalle probabilità al testo: sampling e decoding](09-sampling-decoding/README.it.md)** (50 min): Temperatura, top-p e min-p: i parametri che decidono se il testo sarà monotono o delirante.

## Progetto: Il tuo primo modello linguistico

Scrivi tokenizer, modello e generazione, fai il training su un corpus a tua scelta e pubblica il risultato con una demo.

Circa 14 ore. **Hai finito quando:**

- [ ] La validation loss è riportata accanto alla training loss
- [ ] Dalla demo si possono cambiare temperatura e top-p
- [ ] Una model card descrive i dati usati e i limiti del modello
