"""The JSON-RPC layer under MCP

Instructions in README.md. Check your work with: python learn.py check 20
"""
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
    raise NotImplementedError("your turn")


def call_tool(tools, params):
    """The "tools/call" method. params: {"name", "arguments"}.

    Unknown tool: raise RpcError(-32602, ...). Otherwise return
    {"content": [{"type": "text", "text": str(result)}], "isError": False}; if the tool raises, isError is True
    and the text is the exception message, so the model can correct itself.
    """
    raise NotImplementedError("your turn")
