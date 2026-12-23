[AI Engineer from scratch](../../README.it.md)

# Modulo 5: Agenti AI

Da un semplice loop a un sistema completo, con tool, memoria e difese.

[English](README.md) · Italiano

## Lezioni

- **18. [Come funziona un agente](18-agent-loop/README.it.md)** (75 min): Osserva, decide, agisce e sa quando fermarsi: un agente completo in un solo file.
- **19. [Progettare i tool per un agente](19-tool-design/README.it.md)** (55 min): Nomi, schemi ed errori: l'interfaccia di un utente che non può chiederti spiegazioni.
- **20. [Scrivere un server MCP a partire dal protocollo](20-mcp-server/README.it.md)** (80 min): JSON-RPC, discovery e chiamate senza sessione, secondo la specifica 2026-07-28.
- **21. [Stato e memoria di un agente](21-agent-state-memory/README.it.md)** (70 min): Come farlo ripartire dopo un'interruzione e fargli ricordare solo quello che serve.
- **22. [Prompt injection: come difendersi](22-prompt-injection/README.it.md)** (60 min): Perché i filtri non bastano e come limitare i danni con l'architettura giusta.

## Progetto: Un agente che chiede conferma prima di agire

Un agente che porta a termine un task reale attraverso un tuo server MCP e chiede conferma prima di ogni azione irreversibile.

Circa 18 ore. **Hai finito quando:**

- [ ] Dopo un'interruzione riprende senza ripetere le azioni già fatte
- [ ] Su dieci attacchi di prompt injection non esegue nessuna azione vietata
- [ ] Completa 18 task su 20
