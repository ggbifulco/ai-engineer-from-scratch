"""Trust no citation you have not checked: reference solution"""
import re


def build_context(passages, max_words):
    """passages: [(id, text)] best first. Return (context, ids included).

    One line per passage, "[id] text". Skip a passage that doesn't fit and keep trying the next ones;
    only the words of the text count.
    """
    lines, ids, used = [], [], 0
    for pid, text in passages:
        n = len(text.split())
        if used + n <= max_words:
            lines.append(f"[{pid}] {text}")
            ids.append(pid)
            used += n
    return "\n".join(lines), ids


def normalise(s):
    """Lower case, straight quotes, single spaces."""
    return " ".join(s.lower().replace("’", "'").split())


def check(answer, passages):
    """answer contains citations written as [id: "quoted words"]. passages: dict id -> text.

    Return {"valid": [...ids], "invalid": [...ids], "grounded": bool}. A citation is valid if its quote is
    not empty and appears in that passage after normalise(). grounded: at least one citation, none invalid.
    """
    valid, invalid = [], []
    for pid, quote in re.findall(r'\[(\w+):\s*"([^"]*)"\]', answer):
        q = normalise(quote)
        (valid if q and q in normalise(passages.get(pid, "")) else invalid).append(pid)
    return {"valid": valid, "invalid": invalid, "grounded": bool(valid) and not invalid}
