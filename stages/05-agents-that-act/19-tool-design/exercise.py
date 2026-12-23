"""From a Python function to a tool schema

Instructions in README.md. Check your work with: python learn.py check 19
"""
import inspect
from typing import Literal, get_args, get_origin

TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}


def tool_schema(fn):
    """{"name", "description": the docstring, "parameters": JSON schema} for fn.

    Parameters are str, int, float, bool or Literal of strings ({"type": "string", "enum": [...]}).
    Parameters without a default are "required" (in order); a default is reported as "default".
    Always set "additionalProperties": False. Raise ValueError if the docstring is missing.
    """
    raise NotImplementedError("your turn")


def problems(schema, args):
    """List of messages, empty if args are valid. Check, naming the parameter in each message:
    missing required, unknown names, wrong type (True is not an integer; an int is a valid number), value not in enum.
    """
    raise NotImplementedError("your turn")
