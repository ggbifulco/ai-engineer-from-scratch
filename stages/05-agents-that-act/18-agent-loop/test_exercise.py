from helpers import load

ex = load(__file__)

TOOLS = {"add": lambda a, b: a + b, "fail": lambda: 1 / 0}


def scripted(*decisions):
    it = iter(decisions)
    return lambda messages: next(it)


def test_uses_a_tool_then_answers():
    def model(messages):
        if messages[-1]["role"] == "tool":
            return {"answer": f"It is {messages[-1]['content']}"}
        return {"tool": "add", "args": {"a": 2, "b": 3}}
    assert ex.run_agent(model, TOOLS, "2+3?") == {"answer": "It is 5", "stop": "answered", "steps": 2}


def test_errors_reach_the_model():
    seen = []

    def model(messages):
        seen.append([m["content"] for m in messages if m["role"] == "tool"])
        return [{"tool": "fail", "args": {}}, {"tool": "nope", "args": {}}, {"tool": "add", "args": {"x": 1}}, {"answer": "sorry"}][len(seen) - 1]
    assert ex.run_agent(model, TOOLS, "?")["stop"] == "answered"
    assert len(seen[-1]) == 3 and all(c.startswith("ERROR: ") for c in seen[-1])


def test_detects_repetition_whatever_the_argument_order():
    calls = []
    tools = {"add": lambda a, b: calls.append(1)}
    model = scripted({"tool": "add", "args": {"a": 1, "b": 2}}, {"tool": "add", "args": {"b": 2, "a": 1}}, {"tool": "add", "args": {"a": 1, "b": 2}})
    assert ex.run_agent(model, tools, "?") == {"answer": None, "stop": "repeated_call", "steps": 3}
    assert len(calls) == 2


def test_step_budget():
    n = iter(range(100))
    model = lambda messages: {"tool": "add", "args": {"a": next(n), "b": 0}}
    assert ex.run_agent(model, TOOLS, "?", max_steps=5) == {"answer": None, "stop": "max_steps", "steps": 5}
