from helpers import load

ex = load(__file__)

SYSTEM = list(range(100, 112))  # twelve tokens: three blocks of four


def test_keys_depend_on_the_whole_prefix():
    a, b = ex.block_keys([1, 2, 3, 4, 5, 6, 7, 8], 4), ex.block_keys([9, 2, 3, 4, 5, 6, 7, 8], 4)
    assert len(a) == 2 and a[1] != b[1]
    assert ex.block_keys([1, 2, 3], 4) == []


def test_shared_system_prompt():
    c = ex.PrefixCache(100)
    assert c.request(SYSTEM + [1, 2, 3]) == 0
    assert c.request(SYSTEM + [7, 8, 9, 10, 11]) == 12


def test_one_token_is_always_computed():
    c = ex.PrefixCache(100)
    c.request(SYSTEM)
    assert c.request(SYSTEM) == 11


def test_a_difference_at_the_start_loses_everything():
    c = ex.PrefixCache(100)
    c.request(SYSTEM)
    assert c.request([0] + SYSTEM) == 0


def test_eviction_keeps_capacity_and_drops_tails_first():
    c = ex.PrefixCache(3)
    c.request(SYSTEM + [1, 2, 3, 4])
    assert len(c.blocks) == 3
    assert c.request(SYSTEM + [5]) == 12
    c.request([9] * 8)
    assert len(c.blocks) == 3
    assert c.request(SYSTEM + [5]) == 4
