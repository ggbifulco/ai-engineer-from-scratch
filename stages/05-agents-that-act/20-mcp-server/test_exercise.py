from helpers import load

ex = load(__file__)

import json


def divide(a, b):
    if b == 0:
        raise ValueError("b must not be zero")
    return a / b


LOG = []


def crash(params):
    LOG.append("ran")
    raise RuntimeError("password=hunter2")


METHODS = {"ping": lambda p: {}, "crash": crash, "tools/call": lambda p: ex.call_tool({"divide": divide}, p)}


def send(method="ping", **extra):
    return ex.dispatch(json.dumps({"jsonrpc": "2.0", "method": method, **extra}), METHODS)


def test_success_echoes_the_id():
    assert send(id=7) == {"jsonrpc": "2.0", "id": 7, "result": {}}
    assert send(id=0)["id"] == 0


def test_protocol_errors():
    assert ex.dispatch("{oops", METHODS)["error"]["code"] == -32700
    assert ex.dispatch("[]", METHODS)["error"]["code"] == -32600
    no_version = ex.dispatch('{"id": 3, "method": "ping"}', METHODS)
    assert no_version["error"]["code"] == -32600 and no_version["id"] == 3
    assert send("nope", id=1)["error"]["code"] == -32601


def test_internal_details_stay_internal():
    r = send("crash", id=1)
    assert r["error"]["code"] == -32603
    assert "hunter2" not in json.dumps(r)


def test_notifications_run_but_get_no_reply():
    LOG.clear()
    assert send() is None
    assert send("crash") is None and LOG == ["ran"]
    assert send("nope") is None


def test_tool_failures_are_results():
    ok = send("tools/call", id=1, params={"name": "divide", "arguments": {"a": 6, "b": 3}})["result"]
    assert ok == {"content": [{"type": "text", "text": "2.0"}], "isError": False}
    bad = send("tools/call", id=1, params={"name": "divide", "arguments": {"a": 1, "b": 0}})["result"]
    assert bad["isError"] and "zero" in bad["content"][0]["text"]
    assert send("tools/call", id=1, params={"name": "x"})["error"]["code"] == -32602
