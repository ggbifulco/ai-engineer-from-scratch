"""From messy text to validated data

Instructions in README.md. Check your work with: python learn.py check 11
"""
import json


def extract_json(text):
    """Return the first valid JSON object found in text; raise ValueError if there is none."""
    raise NotImplementedError("your turn")


def ask(call_model, validate, prompt, attempts=3):
    """Call the model until `validate(data)` accepts the extracted object (it raises ValueError otherwise).

    call_model(messages) receives a list of {"role", "content"}. After a failure append the model's answer
    and a user message containing the error text. Return (data, attempts used).
    When attempts run out return (None, attempts).
    """
    raise NotImplementedError("your turn")
