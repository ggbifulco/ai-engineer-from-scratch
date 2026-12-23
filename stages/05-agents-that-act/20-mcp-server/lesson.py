"""An MCP server from the protocol up

JSON-RPC, discovery and sessionless calls, following the 2026-07-28 spec.
https://futureintelligence.space/academy/paths/ai-engineer/mcp-server
"""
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
