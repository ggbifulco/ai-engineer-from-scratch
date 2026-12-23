"""Where the time goes, without leaking secrets: reference solution"""
import re


def self_times(spans):
    """spans: list of dicts id, parent (None for the root), start, end.

    Return dict id -> time not covered by its direct children. Children may overlap (parallel calls):
    count the union of their intervals, not the sum.
    """
    out = {}
    for s in spans:
        covered, reached = 0, s["start"]
        for c in sorted((c for c in spans if c["parent"] == s["id"]), key=lambda c: c["start"]):
            covered += max(0, c["end"] - max(c["start"], reached))
            reached = max(reached, c["end"])
        out[s["id"]] = s["end"] - s["start"] - covered
    return out


def slowest_chain(spans):
    """Ids from the root down, entering each time the child with the longest duration."""
    chain, current = [], None
    while children := [s for s in spans if s["parent"] == current]:
        current = max(children, key=lambda s: s["end"] - s["start"])["id"]
        chain.append(current)
    return chain


def luhn(digits):
    """From the right, double every second digit, subtract 9 if above 9; the sum must be a multiple of 10."""
    total = 0
    for i, d in enumerate(reversed(digits)):
        d = int(d) * (2 if i % 2 else 1)
        total += d - 9 if d > 9 else d
    return total % 10 == 0


def redact(text):
    """Emails -> [email]. Runs of 13-19 digits, possibly split by single spaces or hyphens, -> [card] if luhn() holds."""
    text = re.sub(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", "[email]", text)
    return re.sub(r"(?<!\d)\d(?:[ -]?\d){12,18}(?!\d)", lambda m: "[card]" if luhn(re.sub(r"\D", "", m[0])) else m[0], text)
