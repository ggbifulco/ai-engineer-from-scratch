from helpers import load

ex = load(__file__)

P = {"p1": "Refunds are accepted within 30 days.", "p2": "Shipping   takes two\nworking days."}


def test_context_respects_the_budget_and_skips():
    ctx, ids = ex.build_context([("a", "one two three"), ("b", "x " * 50), ("c", "four")], 5)
    assert ids == ["a", "c"]
    assert ctx == "[a] one two three\n[c] four"


def test_good_answer():
    r = ex.check('You have 30 days [p1: "within 30 days"]. Two days [p2: "takes two working days"].', P)
    assert r == {"valid": ["p1", "p2"], "invalid": [], "grounded": True}


def test_invented_quote_and_wrong_source():
    assert ex.check('[p1: "within 60 days"]', P)["invalid"] == ["p1"]
    assert ex.check('[p2: "within 30 days"]', P)["grounded"] is False
    assert ex.check('[p9: "within 30 days"]', P)["invalid"] == ["p9"]


def test_empty_quote_or_no_citation_is_not_grounded():
    assert ex.check('[p1: ""]', P)["grounded"] is False
    assert ex.check("Trust me.", P)["grounded"] is False
