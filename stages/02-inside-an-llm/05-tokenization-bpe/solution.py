"""Special tokens and streaming: reference solution"""
import codecs
import re


def encode(text, special, allow_special=False):
    """Encode text to ids. Ordinary text becomes its UTF-8 bytes (ids 0-255).

    special: dict of string -> id. When allow_special is True those strings become their single id
    (if two match at the same position the longest wins); otherwise they are plain text.
    """
    if not allow_special or not special:
        return list(text.encode("utf-8"))
    pattern = "|".join(re.escape(s) for s in sorted(special, key=len, reverse=True))
    ids = []
    for piece in re.split(f"({pattern})", text):
        ids += [special[piece]] if piece in special else list(piece.encode("utf-8"))
    return ids


class StreamDecoder:
    """Turns chunks of bytes into text without ever emitting a broken character."""

    def __init__(self):
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def push(self, chunk):
        """Return the text that is certain so far; keep incomplete bytes for later."""
        return self.decoder.decode(chunk)

    def close(self):
        """Return what is left; bytes that never completed a character become '�'."""
        return self.decoder.decode(b"", final=True)
