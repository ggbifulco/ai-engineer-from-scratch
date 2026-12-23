"""Templates that refuse to lie: reference solution"""
import re


def render(template, **values):
    """Replace every {{name}} with its value wrapped as <name>value</name>.

    Raise KeyError for a placeholder without a value and ValueError for a value never used.
    Inside values, escape '<' as '&lt;' so data can't open or close tags. Braces inside a value
    must stay as they are, not be expanded again.
    """
    names = set(re.findall(r"\{\{(\w+)\}\}", template))
    if missing := names - values.keys():
        raise KeyError(f"no value for {sorted(missing)}")
    if unused := values.keys() - names:
        raise ValueError(f"never used: {sorted(unused)}")
    return re.sub(r"\{\{(\w+)\}\}", lambda m: "<{0}>{1}</{0}>".format(m[1], str(values[m[1]]).replace("<", "&lt;")), template)


def compare(old, new):
    """old, new: dict case -> score in [0, 1], same cases.

    Return {"delta": mean(new) - mean(old), "fixed": [...], "broken": [...]} with sorted case names;
    raise ValueError if the cases differ.
    """
    if old.keys() != new.keys():
        raise ValueError("the two runs cover different cases")
    return {
        "delta": sum(new.values()) / len(new) - sum(old.values()) / len(old),
        "fixed": sorted(c for c in old if new[c] > old[c]),
        "broken": sorted(c for c in old if new[c] < old[c]),
    }
