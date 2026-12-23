"""Close the exits: reference solution"""
import re
from urllib.parse import urlsplit


def safe_url(url, allowed):
    """True only for https URLs whose host is in `allowed` or a subdomain of one of them.

    Reject credentials in the URL (https://good.com@evil.com) and explicit ports.
    """
    try:
        parts = urlsplit(url)
        host, port = (parts.hostname or "").lower(), parts.port
    except ValueError:
        return False
    if parts.scheme != "https" or port is not None or "@" in parts.netloc or "\\" in url:
        return False
    return any(host == a or host.endswith("." + a) for a in allowed)


def sanitise(markdown, allowed):
    """Replace images and links to unsafe URLs with their text: ![alt](url) -> alt, [text](url) -> text."""
    def fix(m):
        url = m[2].split()[0] if m[2].split() else ""
        return m[0] if safe_url(url, allowed) else m[1]
    return re.sub(r"!?\[([^\]]*)\]\(([^)]*)\)", fix, markdown)


class Session:
    """Once untrusted content has been read, tools with side effects need a person's approval."""

    def __init__(self, effects):
        self.effects = effects  # dict tool -> "read" | "write"
        self.tainted = False

    def read(self, text, trusted):
        """Record that content entered the context. Taint never goes away. Return text."""
        self.tainted = self.tainted or not trusted
        return text

    def decide(self, tool):
        """"deny" for an unknown tool, "ask" for a write in a tainted session, otherwise "allow"."""
        if tool not in self.effects:
            return "deny"
        return "ask" if self.tainted and self.effects[tool] != "read" else "allow"
