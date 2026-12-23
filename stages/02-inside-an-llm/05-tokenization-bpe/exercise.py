"""Special tokens and streaming

Instructions in README.md. Check your work with: python learn.py check 5
"""
import codecs
import re


def encode(text, special, allow_special=False):
    """Encode text to ids. Ordinary text becomes its UTF-8 bytes (ids 0-255).

    special: dict of string -> id. When allow_special is True those strings become their single id
    (if two match at the same position the longest wins); otherwise they are plain text.
    """
    raise NotImplementedError("your turn")


class StreamDecoder:
    """Turns chunks of bytes into text without ever emitting a broken character."""

    def __init__(self):
        raise NotImplementedError("your turn")

    def push(self, chunk):
        """Return the text that is certain so far; keep incomplete bytes for later."""
        raise NotImplementedError("your turn")

    def close(self):
        """Return what is left; bytes that never completed a character become '�'."""
        raise NotImplementedError("your turn")
