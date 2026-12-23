[AI Engineer from scratch](../../README.it.md)

# Tappa 3: Governare il modello

Ottenere risultati ripetibili da un modello che non hai addestrato tu.

[English](README.md) · Italiano

## Lezioni

- **10. [Il prompt come contratto](10-prompt-contracts/README.it.md)** (60 min): Specifiche, esempi e casi limite: scrivere istruzioni che si possono testare.
- **11. [Output strutturati che non si rompono](11-structured-outputs/README.it.md)** (65 min): Schema, validazione e riparazione: dal testo libero a dati di cui fidarsi.
- **12. [Progettare il contesto](12-context-engineering/README.it.md)** (60 min): Un budget finito di token: cosa mettere, in quale ordine, cosa lasciare fuori.
- **13. [Costo e latenza: fare i conti prima](13-llm-cost-latency/README.it.md)** (55 min): Token, cache, instradamento e batch: ridurre la spesa senza perdere qualità.

## Progetto: Estrattore di documenti affidabile

Fatture, contratti o referti in ingresso, dati validati in uscita. Quello che non torna finisce in revisione.

Circa 10 ore. **È finito quando:**

- [ ] Zero errori non segnalati su 30 documenti
- [ ] Costo per documento misurato e motivato
- [ ] I casi di prova girano a ogni modifica del prompt
