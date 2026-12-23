"""Where the time goes, without leaking secrets

Instructions in README.md. Check your work with: python learn.py check 27
"""
import re


def self_times(spans):
    """spans: list of dicts id, parent (None for the root), start, end.

    Return dict id -> time not covered by its direct children. Children may overlap (parallel calls):
    count the union of their intervals, not the sum.
    """
    raise NotImplementedError("your turn")


def slowest_chain(spans):
    """Ids from the root down, entering each time the child with the longest duration."""
    raise NotImplementedError("your turn")


def luhn(digits):
    """From the right, double every second digit, subtract 9 if above 9; the sum must be a multiple of 10."""
    raise NotImplementedError("your turn")


def redact(text):
    """Emails -> [email]. Runs of 13-19 digits, possibly split by single spaces or hyphens, -> [card] if luhn() holds."""
    raise NotImplementedError("your turn")
