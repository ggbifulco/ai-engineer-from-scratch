"""Trust no citation you have not checked

Instructions in README.md. Check your work with: python learn.py check 16
"""
import re


def build_context(passages, max_words):
    """passages: [(id, text)] best first. Return (context, ids included).

    One line per passage, "[id] text". Skip a passage that doesn't fit and keep trying the next ones;
    only the words of the text count.
    """
    raise NotImplementedError("your turn")


def normalise(s):
    """Lower case, straight quotes, single spaces."""
    return " ".join(s.lower().replace("’", "'").split())


def check(answer, passages):
    """answer contains citations written as [id: "quoted words"]. passages: dict id -> text.

    Return {"valid": [...ids], "invalid": [...ids], "grounded": bool}. A citation is valid if its quote is
    not empty and appears in that passage after normalise(). grounded: at least one citation, none invalid.
    """
    raise NotImplementedError("your turn")
