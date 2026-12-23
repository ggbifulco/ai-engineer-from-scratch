from helpers import load

ex = load(__file__)

import pytest


@pytest.fixture
def path(tmp_path):
    return str(tmp_path / "journal.db")


def test_a_step_runs_once_even_after_a_restart(path):
    charges = []

    def charge(amount):
        charges.append(amount)
        return {"receipt": 42}
    for _ in range(3):
        assert ex.Journal(path).step("run1", "charge", charge, amount=10) == {"receipt": 42}
    assert charges == [10]
    ex.Journal(path).step("run2", "charge", charge, amount=10)
    assert charges == [10, 10]


def test_failed_steps_are_retried(path):
    j, tries = ex.Journal(path), []

    def flaky():
        tries.append(1)
        if len(tries) == 1:
            raise ConnectionError
        return "ok"
    with pytest.raises(ConnectionError):
        j.step("r", "s", flaky)
    assert j.step("r", "s", flaky) == "ok"


def test_none_is_a_result(path):
    j, calls = ex.Journal(path), []
    for _ in range(2):
        assert j.step("r", "s", lambda: calls.append(1)) is None
    assert len(calls) == 1


def test_changed_arguments_are_an_error(path):
    j = ex.Journal(path)
    j.step("r", "s", lambda a, b: a, a=1, b=2)
    assert j.step("r", "s", lambda a, b: a, b=2, a=1) == 1
    with pytest.raises(ValueError):
        j.step("r", "s", lambda a, b: a, a=1, b=3)


def test_approval_survives_a_restart(path):
    with pytest.raises(ex.NeedsApproval):
        ex.Journal(path).require("r", "refund")
    ex.Journal(path).approve("r", "refund")
    assert ex.Journal(path).require("r", "refund") is True
    ex.Journal(path).approve("r", "refund", granted=False)
    assert ex.Journal(path).require("r", "refund") is False
