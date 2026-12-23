[AI Engineer from scratch](../../README.it.md)

# Modulo 3: Lavorare con gli LLM

Come ottenere risultati affidabili da un modello che non hai addestrato tu.

[English](README.md) · Italiano

## Lezioni

- **10. [Il prompt come un contratto](10-prompt-contracts/README.it.md)** (60 min): Requisiti, esempi e casi limite: come scrivere istruzioni che si possono testare.
- **11. [Output strutturati affidabili](11-structured-outputs/README.it.md)** (65 min): Schema, validazione e correzione automatica: come ottenere dal testo libero dati di cui ti puoi fidare.
- **12. [Context engineering: cosa dare al modello](12-context-engineering/README.it.md)** (60 min): I token a disposizione sono limitati: cosa inserire, in che ordine e cosa lasciare fuori.
- **13. [Costi e latenza degli LLM](13-llm-cost-latency/README.it.md)** (55 min): Token, caching, routing e batch: come spendere meno senza perdere qualità.

## Progetto: Estrarre dati affidabili dai documenti

In input fatture, contratti o referti, in output dati già validati. Se qualcosa non torna, il documento passa a una persona.

Circa 10 ore. **Hai finito quando:**

- [ ] Su 30 documenti non c'è neanche un errore non segnalato
- [ ] Hai misurato il costo per documento e sai giustificarlo
- [ ] I test partono a ogni modifica del prompt
