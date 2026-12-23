[AI Engineer from scratch](../../../README.it.md) / [Agenti che agiscono](../README.it.md)

# Un server MCP dal protocollo in su

JSON-RPC, discovery e chiamate senza sessione, secondo la specifica 2026-07-28.

[English](README.md) · Italiano &nbsp;|&nbsp; 80 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/05-agents-that-act/20-mcp-server/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ai-engineer/mcp-server)

## Perché ti serve

Senza uno standard, collegare 5 applicazioni a 10 sistemi richiede 50 integrazioni. Il Model Context Protocol le riduce a 15: ogni sistema espone un server, ogni applicazione parla la stessa lingua. Scriverne uno a mano, una volta, ti permette di leggere i log quando l'SDK non basta.

## Come funziona

MCP è JSON-RPC 2.0 su due trasporti: `stdio` per i processi locali e HTTP per i server remoti. Un server può offrire **strumenti** (azioni scelte dal modello), **risorse** (dati da leggere) e **prompt** (modelli scelti dall'utente).

Dalla revisione 2026-07-28 il protocollo è **senza stato**. Non esistono più `initialize` e l'identificativo di sessione: ogni richiesta porta in `_meta` la versione del protocollo e le capacità del client. `server/discover` è il metodo, obbligatorio per i server, con cui un client può chiedere versioni e capacità. Molti tutorial online descrivono ancora il vecchio handshake: controlla sempre a quale revisione si riferiscono.

## Costruiscilo

Un server minimo per uso didattico. La funzione `handle` riceve un messaggio e ne restituisce uno: facile da testare e indipendente dal trasporto.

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

Nota i due tipi di errore. Un metodo sconosciuto è un errore di **protocollo**. Un argomento sbagliato è un risultato con `isError`, che il modello può leggere e correggere.

Eseguilo: `python learn.py run 20`. Sulla CPU di un portatile stampa (i tempi cambiano):

```text
['2026-07-28']
[{'type': 'text', 'text': '1: Renew the domain in May'}]
True
{'code': -32022, 'message': 'Unsupported protocol version', 'data': {'supported': ['2026-07-28'], 'requested': '2024-11-05'}}
```

## In produzione

Per un server vero usa l'SDK ufficiale: gestisce trasporti, versioni e compatibilità con i client precedenti. Il tuo lavoro è un altro: autenticazione OAuth, permessi per utente, limiti di frequenza, registro di ogni chiamata. Restituisci gli strumenti sempre nello stesso ordine, così i client possono sfruttare la cache del prompt.

## Dove si rompe

- **Un `print` di debug su stdout** corrompe il protocollo in modalità stdio. Usa stderr.
- **Fidarsi dei server altrui.** Le descrizioni degli strumenti finiscono nel contesto del modello: un server malevolo può nasconderci istruzioni.
- **Inoltrare il token dell'utente** a servizi terzi. Ogni token vale per un solo destinatario.

## Esercizio: Lo strato JSON-RPC sotto MCP

I messaggi MCP sono JSON-RPC 2.0. Scrivi il dispatcher che ogni server nasconde: codici d'errore standard, notifiche senza risposta, e la distinzione fra un errore di **protocollo** e uno **strumento** fallito, che il modello deve poter leggere.

Completa [`exercise.py`](exercise.py), poi esegui dalla cartella principale del repository:

```bash
python learn.py check 20
```

Sei bloccato? Leggi [`test_exercise.py`](test_exercise.py): mostra cosa deve fare ogni funzione. Quando hai finito, confronta con [`solution.py`](solution.py).

## Prova tu

Con l'SDK ufficiale esponi un servizio che usi: tre strumenti, di cui uno che scrive e richiede conferma. **È fatto quando** funziona in due client diversi e hai test sia per gli errori di protocollo sia per quelli dello strumento.

## Controlla di aver capito

**1. Cosa è cambiato con la revisione 2026-07-28?**

- **A.** Il protocollo non usa più JSON
- **B.** Sono spariti handshake e sessione: ogni richiesta porta versione e capacità
- **C.** Gli strumenti sono stati rimossi

<details>
<summary>Risposta</summary>

**B.** Senza sessione, qualunque istanza del server può rispondere a qualunque richiesta.

</details>

**2. Come conservi uno stato tra due chiamate?**

- **A.** Restituendo un identificativo che il modello ripassa come argomento
- **B.** In una variabile globale
- **C.** Non è possibile

<details>
<summary>Risposta</summary>

**A.** Lo stato diventa esplicito: `basket_id` è un argomento come gli altri.

</details>

## Per approfondire

- [MCP specification 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/)
- [MCP blog: the 2026-07-28 release](https://blog.modelcontextprotocol.io/posts/2026-07-28/)

---

[← 19. Progettare strumenti per un modello](../19-tool-design/README.it.md) &nbsp;·&nbsp; [21. Stato, memoria e ripresa →](../21-agent-state-memory/README.it.md)
