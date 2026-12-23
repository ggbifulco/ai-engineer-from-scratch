"""Prefix caching

Instructions in README.md. Check your work with: python learn.py check 26
"""
from collections import OrderedDict


def block_keys(tokens, size):
    """One key per complete block of `size` tokens. A key must depend on the block and on all the previous ones."""
    raise NotImplementedError("your turn")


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
        raise NotImplementedError("your turn")
