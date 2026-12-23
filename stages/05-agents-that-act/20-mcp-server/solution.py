"""The JSON-RPC layer under MCP: reference solution"""
import json


class RpcError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def dispatch(raw, methods):
    """raw: one JSON-RPC 2.0 message as text. methods: dict name -> function(params: dict).

    Return the response dict, or None for a notification (a request without "id"), which is executed
    but never answered, not even when it fails. Errors: {"jsonrpc": "2.0", "id", "error": {"code", "message"}}
      -32700 not JSON (id None)     -32600 not a valid request (id if known, else None)
      -32601 unknown method         -32603 any unexpected exception, without leaking its text
    A method may raise RpcError to choose its own code.
    """
    def error(id_, code, message):
        return {"jsonrpc": "2.0", "id": id_, "error": {"code": code, "message": message}}
    try:
        msg = json.loads(raw)
    except json.JSONDecodeError:
        return error(None, -32700, "parse error")
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
        return error(msg.get("id") if isinstance(msg, dict) else None, -32600, "invalid request")
    try:
        if msg["method"] not in methods:
            raise RpcError(-32601, f"method not found: {msg['method']}")
        response = {"jsonrpc": "2.0", "id": msg.get("id"), "result": methods[msg["method"]](msg.get("params", {}))}
    except RpcError as e:
        response = error(msg.get("id"), e.code, str(e))
    except Exception:
        response = error(msg.get("id"), -32603, "internal error")
    return response if "id" in msg else None


def call_tool(tools, params):
    """The "tools/call" method. params: {"name", "arguments"}.

    Unknown tool: raise RpcError(-32602, ...). Otherwise return
    {"content": [{"type": "text", "text": str(result)}], "isError": False}; if the tool raises, isError is True
    and the text is the exception message, so the model can correct itself.
    """
    if params.get("name") not in tools:
        raise RpcError(-32602, f"unknown tool: {params.get('name')}")
    try:
        text, failed = str(tools[params["name"]](**params.get("arguments", {}))), False
    except Exception as e:
        text, failed = str(e), True
    return {"content": [{"type": "text", "text": text}], "isError": failed}
