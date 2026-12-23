from helpers import load

ex = load(__file__)

def msg(role, text):
    return {"role": role, "content": text}


CHAT = [msg("system", "be kind"), msg("user", "one " * 50), msg("assistant", "two " * 50), msg("user", "three"),
        msg("assistant", "calling tool"), msg("tool", "result a"), msg("tool", "result b"), msg("assistant", "done"), msg("user", "thanks")]
label = lambda dropped: f"{len(dropped)} messages"


def test_short_conversations_are_untouched():
    assert ex.compact(CHAT, 10_000, label) is CHAT


def test_structure_after_compaction():
    out = ex.compact(CHAT, 50, label, keep_last=2)
    assert out == [CHAT[0], msg("user", "Summary so far: 6 messages"), CHAT[-2], CHAT[-1]]


def test_tool_results_keep_their_call():
    for keep in (3, 4):
        out = ex.compact(CHAT, 50, label, keep_last=keep)
        assert out[2] == msg("assistant", "calling tool")
        assert out[1]["content"] == "Summary so far: 3 messages"


def test_nothing_to_drop():
    assert ex.compact(CHAT, 5, label, keep_last=20) == CHAT


def test_input_is_not_modified():
    before = [dict(m) for m in CHAT]
    ex.compact(CHAT, 50, label)
    assert CHAT == before
