"""Resume without paying twice: reference solution"""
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
        encoded = json.dumps(args, sort_keys=True)
        row = self.db.execute("SELECT args, result FROM steps WHERE run = ? AND name = ?", (run, name)).fetchone()
        if row:
            if row[0] != encoded:
                raise ValueError(f"step {name} already ran with different arguments")
            return json.loads(row[1])
        result = fn(**args)
        with self.db:
            self.db.execute("INSERT INTO steps VALUES (?, ?, ?, ?)", (run, name, encoded, json.dumps(result)))
        return result

    def approve(self, run, name, granted=True):
        """Record a person's decision; the latest one wins."""
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO approvals VALUES (?, ?, ?)", (run, name, int(granted)))

    def require(self, run, name):
        """Return True or False once a decision exists, otherwise raise NeedsApproval."""
        row = self.db.execute("SELECT granted FROM approvals WHERE run = ? AND name = ?", (run, name)).fetchone()
        if row is None:
            raise NeedsApproval(name)
        return bool(row[0])
