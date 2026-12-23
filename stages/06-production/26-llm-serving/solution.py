"""Prefix caching: reference solution"""
from collections import OrderedDict


def block_keys(tokens, size):
    """One key per complete block of `size` tokens. A key must depend on the block and on all the previous ones."""
    keys, previous = [], None
    for i in range(0, len(tokens) - size + 1, size):
        previous = hash((previous, tuple(tokens[i:i + size])))
        keys.append(previous)
    return keys


class PrefixCache:
    """Holds at most `capacity` blocks and evicts the least recently used."""

    def __init__(self, capacity, block=4):
        self.capacity, self.block = capacity, block
        self.blocks = OrderedDict()

    def request(self, tokens):
        """Serve a prompt. Return how many of its tokens were already cached.

        Count only the leading run of cached blocks, and always leave at least one token to compute
        (the model needs it to produce the next one). Then store all the prompt's blocks as recently used,
        the earliest ones as the most recent, so a chain is evicted from its tail.
        """
        keys = block_keys(tokens, self.block)
        hit = 0
        while hit < len(keys) and keys[hit] in self.blocks:
            hit += 1
        for key in reversed(keys):
            self.blocks[key] = True
            self.blocks.move_to_end(key)
        while len(self.blocks) > self.capacity:
            self.blocks.popitem(last=False)
        return min(hit * self.block, len(tokens) - 1) if tokens else 0
