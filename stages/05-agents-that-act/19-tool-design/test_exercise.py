from helpers import load

ex = load(__file__)

from typing import Literal
import pytest


def forecast(city: str, days: int = 3, unit: Literal["C", "F"] = "C"):
    """Weather forecast for a city."""


SCHEMA = {
    "name": "forecast", "description": "Weather forecast for a city.",
    "parameters": {
        "type": "object", "required": ["city"], "additionalProperties": False,
        "properties": {"city": {"type": "string"}, "days": {"type": "integer", "default": 3},
                       "unit": {"type": "string", "enum": ["C", "F"], "default": "C"}},
    },
}


def test_schema():
    assert ex.tool_schema(forecast) == SCHEMA


def test_docstring_is_mandatory():
    def silent(x: int): ...
    with pytest.raises(ValueError):
        ex.tool_schema(silent)


def test_valid_arguments():
    assert ex.problems(SCHEMA, {"city": "Rome", "days": 2, "unit": "F"}) == []


@pytest.mark.parametrize("args, culprit", [
    ({}, "city"), ({"city": "Rome", "day": 2}, "day"), ({"city": 5}, "city"),
    ({"city": "Rome", "days": True}, "days"), ({"city": "Rome", "days": "2"}, "days"), ({"city": "Rome", "unit": "K"}, "unit"),
])
def test_each_problem_names_the_parameter(args, culprit):
    found = ex.problems(SCHEMA, args)
    assert len(found) == 1 and f"'{culprit}'" in found[0]


def test_reports_everything_at_once():
    assert len(ex.problems(SCHEMA, {"days": "x", "foo": 1})) == 3
