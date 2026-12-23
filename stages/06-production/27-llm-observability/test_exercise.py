from helpers import load

ex = load(__file__)

def span(id, parent, start, end):
    return {"id": id, "parent": parent, "start": start, "end": end}


TRACE = [span("request", None, 0, 100), span("search", "request", 10, 40), span("rerank", "request", 30, 50),
         span("model", "request", 55, 95), span("retry", "model", 60, 90)]


def test_parallel_children_are_not_counted_twice():
    assert ex.self_times(TRACE) == {"request": 20, "search": 30, "rerank": 20, "model": 10, "retry": 30}


def test_child_inside_another_child():
    t = [span("r", None, 0, 10), span("a", "r", 0, 8), span("b", "r", 2, 4)]
    assert ex.self_times(t)["r"] == 2


def test_chain():
    assert ex.slowest_chain(TRACE) == ["request", "model", "retry"]
    assert ex.slowest_chain([]) == []


def test_luhn():
    assert ex.luhn("4242424242424242")
    assert not ex.luhn("4242424242424241")


def test_redaction():
    assert ex.redact("Write to anna.rossi+x@mail.example.com, card 4242 4242 4242 4242.") == "Write to [email], card [card]."
    assert ex.redact("order 1234567890123456, 3 items") == "order 1234567890123456, 3 items"
