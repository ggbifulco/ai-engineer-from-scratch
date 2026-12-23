from helpers import load

ex = load(__file__)

SPECIAL = {"<|end|>": 256, "<|end|>!": 257}


def test_user_text_cannot_forge_special_tokens():
    ids = ex.encode("bye<|end|>", SPECIAL)
    assert 256 not in ids
    assert bytes(ids).decode() == "bye<|end|>"


def test_allowed_special_tokens_and_longest_match():
    assert ex.encode("a<|end|>b", SPECIAL, allow_special=True) == [97, 256, 98]
    assert ex.encode("<|end|>!", SPECIAL, allow_special=True) == [257]


def test_plain_text_survives():
    assert ex.encode("città", {}, allow_special=True) == list("città".encode())


def test_streaming_never_breaks_a_character():
    data = "Perché 🚀 no?".encode()
    d = ex.StreamDecoder()
    parts = [d.push(bytes([b])) for b in data]
    assert "".join(parts) + d.close() == "Perché 🚀 no?"
    assert "�" not in "".join(parts)


def test_truncated_stream():
    d = ex.StreamDecoder()
    assert d.push("🚀".encode()[:2]) == ""
    assert "�" in d.close()
