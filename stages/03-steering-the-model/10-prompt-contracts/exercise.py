"""Templates that refuse to lie

Instructions in README.md. Check your work with: python learn.py check 10
"""
import re


def render(template, **values):
    """Replace every {{name}} with its value wrapped as <name>value</name>.

    Raise KeyError for a placeholder without a value and ValueError for a value never used.
    Inside values, escape '<' as '&lt;' so data can't open or close tags. Braces inside a value
    must stay as they are, not be expanded again.
    """
    raise NotImplementedError("your turn")


def compare(old, new):
    """old, new: dict case -> score in [0, 1], same cases.

    Return {"delta": mean(new) - mean(old), "fixed": [...], "broken": [...]} with sorted case names;
    raise ValueError if the cases differ.
    """
    raise NotImplementedError("your turn")
