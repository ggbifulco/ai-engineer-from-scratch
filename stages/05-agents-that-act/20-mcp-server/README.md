[AI Engineer from scratch](../../../README.md) / [Agents that act](../README.md)

# An MCP server from the protocol up

JSON-RPC, discovery and sessionless calls, following the 2026-07-28 spec.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 80 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/05-agents-that-act/20-mcp-server/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ai-engineer/mcp-server)

## Why you need it

Without a standard, connecting 5 applications to 10 systems takes 50 integrations. The Model Context Protocol brings that to 15: each system exposes a server, each application speaks one language. Writing one by hand, once, lets you read the logs when the SDK is not enough.

## How it works

MCP is JSON-RPC 2.0 over two transports: `stdio` for local processes and HTTP for remote servers. A server can offer **tools** (actions chosen by the model), **resources** (data to read) and **prompts** (templates chosen by the user).

Since the 2026-07-28 revision the protocol is **stateless**. `initialize` and the session id are gone: each request carries the protocol version and client capabilities in `_meta`. `server/discover` is the method, mandatory for servers, through which a client can ask for versions and capabilities. Many online tutorials still describe the old handshake: always check which revision they refer to.

## Build it

A minimal server for learning purposes. The `handle` function takes a message and returns one: easy to test and independent of transport.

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

Notice the two kinds of error. An unknown method is a **protocol** error. A bad argument is a result with `isError`, which the model can read and correct.

Run it: `python learn.py run 20`. On a laptop CPU it prints (times will differ):

```text
['2026-07-28']
[{'type': 'text', 'text': '1: Renew the domain in May'}]
True
{'code': -32022, 'message': 'Unsupported protocol version', 'data': {'supported': ['2026-07-28'], 'requested': '2024-11-05'}}
```

## In production

For a real server use the official SDK: it handles transports, versions and compatibility with older clients. Your job is elsewhere: OAuth authentication, per-user permissions, rate limits, a record of each call. Always return tools in the same order so clients can benefit from prompt caching.

## Where it breaks

- **A debug `print` to stdout** corrupts the protocol in stdio mode. Use stderr.
- **Trusting other people's servers.** Tool descriptions enter the model's context: a malicious server can hide instructions there.
- **Forwarding the user's token** to third parties. Each token is meant for one recipient.

## Exercise: The JSON-RPC layer under MCP

MCP messages are JSON-RPC 2.0. Write the dispatcher that every server hides: standard error codes, notifications that get no reply, and the distinction between a **protocol** error and a **tool** that failed, which the model must be able to read.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 20
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

With the official SDK expose a service you use: three tools, one of which writes and requires confirmation. **Done when** it works in two different clients and you have tests for both protocol errors and tool errors.

## Check your understanding

**1. What changed with the 2026-07-28 revision?**

- **A.** The protocol no longer uses JSON
- **B.** Handshake and session are gone: each request carries version and capabilities
- **C.** Tools were removed

<details>
<summary>Answer</summary>

**B.** With no session, any server instance can answer any request.

</details>

**2. How do you keep state between two calls?**

- **A.** Return a handle the model passes back as an argument
- **B.** In a global variable
- **C.** It is impossible

<details>
<summary>Answer</summary>

**A.** State becomes explicit: `basket_id` is an argument like any other.

</details>

## Go deeper

- [MCP specification 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/)
- [MCP blog: the 2026-07-28 release](https://blog.modelcontextprotocol.io/posts/2026-07-28/)

---

[← 19. Designing tools for a model](../19-tool-design/README.md) &nbsp;·&nbsp; [21. State, memory and resuming →](../21-agent-state-memory/README.md)
