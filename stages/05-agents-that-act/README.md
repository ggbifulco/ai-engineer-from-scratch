[AI Engineer from scratch](../../README.md)

# Stage 5: Agents that act

From the basic loop to a system with tools, state and defences.

English · [Italiano](README.it.md)

## Lessons

- **18. [The agent loop](18-agent-loop/README.md)** (75 min): Observe, decide, act, stop: a complete agent in one file.
- **19. [Designing tools for a model](19-tool-design/README.md)** (55 min): Names, schemas and errors: the user interface of someone who cannot ask for help.
- **20. [An MCP server from the protocol up](20-mcp-server/README.md)** (80 min): JSON-RPC, discovery and sessionless calls, following the 2026-07-28 spec.
- **21. [State, memory and resuming](21-agent-state-memory/README.md)** (70 min): Agents that survive a restart and remember only what matters.
- **22. [Prompt injection: defence by design](22-prompt-injection/README.md)** (60 min): Why filters are not enough and how architecture limits the damage.

## Project: Working agent with human approval

An agent that performs a real task through your own MCP server and asks before any irreversible action.

About 18 hours. **Done when:**

- [ ] Resumes after an interruption without repeating actions
- [ ] Ten prompt injection attacks, zero forbidden actions executed
- [ ] 18 of 20 tasks completed
