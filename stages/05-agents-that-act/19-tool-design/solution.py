"""From a Python function to a tool schema: reference solution"""
import inspect
from typing import Literal, get_args, get_origin

TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}


def tool_schema(fn):
    """{"name", "description": the docstring, "parameters": JSON schema} for fn.

    Parameters are str, int, float, bool or Literal of strings ({"type": "string", "enum": [...]}).
    Parameters without a default are "required" (in order); a default is reported as "default".
    Always set "additionalProperties": False. Raise ValueError if the docstring is missing.
    """
    if not fn.__doc__:
        raise ValueError(f"{fn.__name__}: a tool needs a docstring, the model reads it")
    properties, required = {}, []
    for name, p in inspect.signature(fn).parameters.items():
        if get_origin(p.annotation) is Literal:
            properties[name] = {"type": "string", "enum": list(get_args(p.annotation))}
        else:
            properties[name] = {"type": TYPES[p.annotation]}
        if p.default is inspect.Parameter.empty:
            required.append(name)
        else:
            properties[name]["default"] = p.default
    return {
        "name": fn.__name__, "description": inspect.getdoc(fn),
        "parameters": {"type": "object", "properties": properties, "required": required, "additionalProperties": False},
    }


def problems(schema, args):
    """List of messages, empty if args are valid. Check, naming the parameter in each message:
    missing required, unknown names, wrong type (True is not an integer; an int is a valid number), value not in enum.
    """
    params, out = schema["parameters"], []
    out += [f"missing required parameter '{n}'" for n in params["required"] if n not in args]
    accepted = {"string": str, "integer": int, "number": (int, float), "boolean": bool}
    for name, value in args.items():
        spec = params["properties"].get(name)
        if spec is None:
            out.append(f"unknown parameter '{name}', use: {', '.join(params['properties'])}")
        elif not isinstance(value, accepted[spec["type"]]) or (isinstance(value, bool) and spec["type"] != "boolean"):
            out.append(f"'{name}' must be a {spec['type']}")
        elif "enum" in spec and value not in spec["enum"]:
            out.append(f"'{name}' must be one of {spec['enum']}")
    return out
