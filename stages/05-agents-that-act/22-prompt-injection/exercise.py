"""Close the exits

Instructions in README.md. Check your work with: python learn.py check 22
"""
import re
from urllib.parse import urlsplit


def safe_url(url, allowed):
    """True only for https URLs whose host is in `allowed` or a subdomain of one of them.

    Reject credentials in the URL (https://good.com@evil.com) and explicit ports.
    """
    raise NotImplementedError("your turn")


def sanitise(markdown, allowed):
    """Replace images and links to unsafe URLs with their text: ![alt](url) -> alt, [text](url) -> text."""
    raise NotImplementedError("your turn")


class Session:
    """Once untrusted content has been read, tools with side effects need a person's approval."""

    def __init__(self, effects):
        self.effects = effects  # dict tool -> "read" | "write"
        self.tainted = False

    def read(self, text, trusted):
        """Record that content entered the context. Taint never goes away. Return text."""
        raise NotImplementedError("your turn")

    def decide(self, tool):
        """"deny" for an unknown tool, "ask" for a write in a tainted session, otherwise "allow"."""
        raise NotImplementedError("your turn")
