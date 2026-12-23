[AI Engineer from scratch](../../README.it.md)

# Tappa 5: Agenti che agiscono

Dal ciclo base a un sistema con strumenti, stato e difese.

[English](README.md) · Italiano

## Lezioni

- **18. [Il ciclo di un agente](18-agent-loop/README.it.md)** (75 min): Osserva, decidi, agisci, fermati: un agente completo in un file.
- **19. [Progettare strumenti per un modello](19-tool-design/README.it.md)** (55 min): Nomi, schemi ed errori: l'interfaccia utente di chi non può chiedere aiuto.
- **20. [Un server MCP dal protocollo in su](20-mcp-server/README.it.md)** (80 min): JSON-RPC, discovery e chiamate senza sessione, secondo la specifica 2026-07-28.
- **21. [Stato, memoria e ripresa](21-agent-state-memory/README.it.md)** (70 min): Agenti che sopravvivono a un riavvio e ricordano solo ciò che serve.
- **22. [Prompt injection: difendersi per progetto](22-prompt-injection/README.it.md)** (60 min): Perché i filtri non bastano e come limitare i danni con l'architettura.

## Progetto: Agente operativo con approvazione umana

Un agente che svolge un compito reale tramite un tuo server MCP e chiede conferma prima di ogni azione irreversibile.

Circa 18 ore. **È finito quando:**

- [ ] Riprende dopo un'interruzione senza ripetere azioni
- [ ] Dieci attacchi di prompt injection, zero azioni vietate eseguite
- [ ] 18 compiti su 20 completati
