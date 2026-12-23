from helpers import load

ex = load(__file__)

import pytest


def test_ignores_chatter_and_fences():
    assert ex.extract_json('Sure!\n```json\n{"a": {"b": 1}}\n```\nHope it helps {really}') == {"a": {"b": 1}}


def test_braces_inside_strings():
    assert ex.extract_json('{"text": "a } and a { and \\" too"}') == {"text": 'a } and a { and " too'}


def test_skips_a_broken_candidate():
    assert ex.extract_json("use {placeholder} like {\"ok\": true}") == {"ok": True}


def test_nothing_to_find():
    with pytest.raises(ValueError):
        ex.extract_json("I can't do that")


def positive(data):
    if data.get("total", -1) < 0:
        raise ValueError("total must be positive")


def test_error_goes_back_to_the_model():
    seen = []

    def model(messages):
        seen.append(messages)
        return '{"total": 5}' if "total must be positive" in messages[-1]["content"] else '{"total": -5}'
    assert ex.ask(model, positive, "extract") == ({"total": 5}, 2)
    assert [m["role"] for m in seen[1]] == ["user", "assistant", "user"]


def test_gives_up():
    assert ex.ask(lambda m: "no", positive, "extract", attempts=2) == (None, 2)
