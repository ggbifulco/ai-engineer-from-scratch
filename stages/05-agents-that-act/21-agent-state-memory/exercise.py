"""Resume without paying twice

Instructions in README.md. Check your work with: python learn.py check 21
"""
import json
import sqlite3


class NeedsApproval(Exception):
    """Raised when a step must wait for a person."""


class Journal:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS steps (run TEXT, name TEXT, args TEXT, result TEXT, PRIMARY KEY (run, name))")
        self.db.execute("CREATE TABLE IF NOT EXISTS approvals (run TEXT, name TEXT, granted INTEGER, PRIMARY KEY (run, name))")
        self.db.commit()

    def step(self, run, name, fn, **args):
        """Run fn(**args) once per (run, name), store the JSON result, and return it.

        On later calls return the stored result without calling fn. If the stored args differ
        raise ValueError. If fn raises, store nothing.
        """
        raise NotImplementedError("your turn")

    def approve(self, run, name, granted=True):
        """Record a person's decision; the latest one wins."""
        raise NotImplementedError("your turn")

    def require(self, run, name):
        """Return True or False once a decision exists, otherwise raise NeedsApproval."""
        raise NotImplementedError("your turn")
