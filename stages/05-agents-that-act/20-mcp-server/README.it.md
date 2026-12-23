[AI Engineer from scratch](../../../README.it.md) / [Agenti AI](../README.it.md)

# Scrivere un server MCP a partire dal protocollo

JSON-RPC, discovery e chiamate senza sessione, secondo la specifica 2026-07-28.

[English](README.md) · Italiano &nbsp;|&nbsp; 80 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/05-agents-that-act/20-mcp-server/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/mcp-server)

## A cosa serve

Senza uno standard, per collegare 5 applicazioni a 10 sistemi servono 50 integrazioni. Con il Model Context Protocol ne bastano 15, perché ogni sistema espone un server e tutte le applicazioni parlano la stessa lingua. Se ne scrivi uno a mano, saprai leggere i log quando l'SDK non basta più.

## Come funziona

MCP si basa su JSON-RPC 2.0 e ha due modalità di trasporto: `stdio` per i processi locali e HTTP per i server remoti. Un server può mettere a disposizione **tool** (azioni scelte dal modello), **resource** (dati da leggere) e **prompt** (template scelti dall'utente).

Dalla revisione 2026-07-28 il protocollo è **stateless**. `initialize` e l'ID di sessione non esistono più: ogni richiesta riporta in `_meta` la versione del protocollo e le capability del client. Con `server/discover`, un metodo che tutti i server devono implementare, il client può chiedere versioni e capability supportate. Molti tutorial online descrivono ancora il vecchio handshake, quindi controlla sempre a quale revisione si riferiscono.

## Scriviamo il codice

Scriviamo un server minimale, a scopo didattico. La funzione `handle` riceve un messaggio e ne restituisce uno: è facile da testare e non dipende dal trasporto.

```python
import json, sys

VERSION = "2026-07-28"
META = "io.modelcontextprotocol/"
NOTES = {"1": "Renew the domain in May", "2": "Call the accountant"}

TOOLS = [{
    "name": "search_notes",
    "description": "Find notes containing a word. Returns id and text.",
    "inputSchema": {"type": "object", "required": ["word"],
                    "properties": {"word": {"type": "string", "description": "one keyword"}}},
}]

def handle(msg):
    if "id" not in msg: return None                          # notification: never answer
    rid, params = msg["id"], msg.get("params", {})
    ok = lambda **r: {"jsonrpc": "2.0", "id": rid, "result": {"resultType": "complete", **r}}
    err = lambda code, text, **data: {"jsonrpc": "2.0", "id": rid,
                                      "error": {"code": code, "message": text, "data": data}}

    asked = params.get("_meta", {}).get(META + "protocolVersion")
    if asked != VERSION:                                     # checked on every request, no session
        return err(-32022, "Unsupported protocol version", supported=[VERSION], requested=asked)

    match msg["method"]:
        case "server/discover":
            return ok(supportedVersions=[VERSION], capabilities={"tools": {}},
                      _meta={META + "serverInfo": {"name": "notes", "version": "0.1.0"}},
                      ttlMs=3_600_000, cacheScope="public")
        case "tools/list":
            return ok(tools=TOOLS, ttlMs=300_000, cacheScope="public")
        case "tools/call" if params.get("name") == "search_notes":
            word = params.get("arguments", {}).get("word")
            if not isinstance(word, str) or not word:        # tool-level failure: the model can fix it
                return ok(content=[{"type": "text", "text": "'word' must be a non-empty string"}], isError=True)
            hits = [f"{i}: {t}" for i, t in NOTES.items() if word.lower() in t.lower()]
            return ok(content=[{"type": "text", "text": "\n".join(hits) or "No notes found"}], isError=False)
        case "tools/call": return err(-32602, f"Unknown tool: {params.get('name')}")
        case _: return err(-32601, "Method not found")

def serve_stdio():                                           # one JSON message per line
    for line in sys.stdin:
        reply = handle(json.loads(line))
        if reply: print(json.dumps(reply), flush=True)       # stdout is the protocol: log to stderr

def request(method, version=VERSION, **params):
    meta = {META + "protocolVersion": version, META + "clientCapabilities": {},
            META + "clientInfo": {"name": "test", "version": "0"}}
    return handle({"jsonrpc": "2.0", "id": 1, "method": method, "params": {**params, "_meta": meta}})

print(request("server/discover")["result"]["supportedVersions"])
print(request("tools/call", name="search_notes", arguments={"word": "may"})["result"]["content"])
print(request("tools/call", name="search_notes", arguments={})["result"]["isError"])
print(request("tools/list", version="2024-11-05")["error"])
```

Nota la differenza tra i due tipi di errore. Un metodo sconosciuto è un errore di **protocollo**, mentre un argomento sbagliato produce un risultato con `isError`, che il modello può leggere e correggere.

Per eseguirlo: `python learn.py run 20`. Su un portatile, senza GPU, l'output è questo (i tempi possono cambiare):

```text
['2026-07-28']
[{'type': 'text', 'text': '1: Renew the domain in May'}]
True
{'code': -32022, 'message': 'Unsupported protocol version', 'data': {'supported': ['2026-07-28'], 'requested': '2024-11-05'}}
```

## In produzione

Per un server vero usa l'SDK ufficiale, che gestisce trasporto, versioni e compatibilità con i client più vecchi. A te resta il lavoro che conta: autenticazione OAuth, permessi per utente, rate limit e log di ogni chiamata. Restituisci i tool sempre nello stesso ordine, così i client possono sfruttare il prompt caching.

## Errori tipici

- **Un `print` di debug su stdout.** In modalità stdio corrompe il protocollo: scrivi su stderr.
- **Fidarsi dei server di altri.** Le descrizioni dei tool finiscono nel contesto del modello e un server malevolo può nasconderci dentro delle istruzioni.
- **Inoltrare il token dell'utente** a servizi di terze parti. Ogni token deve valere per un solo destinatario.

## Esercizio: Il livello JSON-RPC di un server MCP

I messaggi MCP sono in formato JSON-RPC 2.0. Scrivi il dispatcher che sta dentro ogni server: codici di errore standard, notifiche senza risposta e la distinzione tra un errore di **protocollo** e un **tool** che fallisce, perché in quel caso il modello deve poter leggere che cosa è successo.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 20
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

Con l'SDK ufficiale esponi un servizio che usi davvero, attraverso tre tool: almeno uno deve scrivere dati e chiedere conferma. **Hai finito quando** il server funziona in due client diversi e hai i test sia per gli errori di protocollo sia per quelli dei tool.

## Mettiti alla prova

**1. Cosa è cambiato con la revisione 2026-07-28?**

- **A.** Il protocollo non usa più JSON
- **B.** Handshake e sessione non esistono più: ogni richiesta contiene versione e capability
- **C.** I tool sono stati eliminati

<details>
<summary>Risposta</summary>

**B.** Senza sessione, qualunque istanza del server può rispondere a qualunque richiesta.

</details>

**2. Come mantieni uno stato tra due chiamate?**

- **A.** Restituendo un ID che il modello ripassa come argomento
- **B.** Con una variabile globale
- **C.** Non è possibile

<details>
<summary>Risposta</summary>

**A.** Lo stato diventa esplicito: `basket_id` è un argomento come tutti gli altri.

</details>

## Per approfondire

- [MCP specification 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/)
- [MCP blog: the 2026-07-28 release](https://blog.modelcontextprotocol.io/posts/2026-07-28/)

---

[← 19. Progettare i tool per un agente](../19-tool-design/README.it.md) &nbsp;·&nbsp; [21. Stato e memoria di un agente →](../21-agent-state-memory/README.it.md)
