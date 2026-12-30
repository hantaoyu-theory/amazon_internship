"""Within-story predicate linking. No access to source answers or derivations."""

import re
from functools import cache
from pathlib import Path

from . import naming

PREDICATE = re.compile(r"\b([a-z][a-z0-9_]*)\(([a-zA-Z][\w]*)\)")
IGNORE = {"or", "and", "the", "his", "their", "her", "its", "own", "also"}
SUFFIXES = (
    "_for_themselves",
    "_for_himself",
    "_for_herself",
    "_themselves",
    "_herself",
    "_himself",
    "_itself",
)
AUXILIARY = {
    "have",
    "possess",
    "demonstrate",
    "exhibit",
    "show",
    "display",
    "has",
    "had",
}


@cache
def manual():
    table = {}
    path = Path(__file__).with_suffix(".tsv")
    if path.exists():
        for line in path.read_text().splitlines():
            if line and not line.startswith("#"):
                a, b = line.split("\t")
                assert a != b and a not in table
                table[a] = b
    return table


def bases(w):
    """Possible verb stems. Only select one if it exists in this document."""
    if w.endswith("ing") and len(w) > 4:
        base = w[:-3]
        yield base
        yield base + "e"
        if base[-1:] == base[-2:-1]:
            yield base[:-1]
        if base.endswith("y"):
            yield base[:-1] + "ie"
    if w.endswith("ed") and len(w) > 3:
        yield w[:-1]
        yield w[:-2]
        if w.endswith("ied"):
            yield w[:-3] + "y"
    yield naming.base(w)


def variants(name):
    if name in manual():
        yield manual()[name], "alias"
    if name.startswith(("having_", "had_")):
        yield "have_" + name.split("_", 1)[1], "tense"
    if name.startswith(
        (
            "to_",
            "always_",
            "often_",
            "also_",
            "regularly_",
            "tend_to_",
            "able_to_",
            "can_",
            "likely_to_",
        )
    ):
        yield re.sub(r"^(?:tend_to|able_to|likely_to|\w+?)_", "", name), "aspect"
    token, sep, other = name.partition("_")
    for base in bases(token):
        yield base + sep + other, "tense"
    if other and token in AUXILIARY:
        yield "have_" + other, "possession"
        yield other, "possession"
    if other and token in {"remain", "become", "stay", "being", "known", "considered"}:
        yield other, "state"
    if name.endswith(SUFFIXES):
        yield (
            next(name.removesuffix(s) for s in SUFFIXES if name.endswith(s)),
            "reflexive",
        )
    if (
        name.endswith("s")
        and "_" in name
        and not name.endswith(("us", "ss", "is", "ness", "ics"))
    ):
        yield name[:-1], "number"
    compact = "_".join(w for w in name.split("_") if w not in IGNORE)
    if compact != name:
        yield compact, "determiner"


def link(forms):
    names = {m[1] for f in forms for m in PREDICATE.finditer(f)}
    table = {}
    flags = set()
    changes = []
    for name in sorted(names):
        for target, kind in variants(name):
            if target != name and target in names:
                if target in table and table[target] == name:
                    continue
                table[name] = target
                if kind in {"alias", "possession", "aspect", "state"}:
                    flags.add("interpretive_alias")
                changes.append((name, target, kind))
                break
    for name, first in table.items():
        trail = {name}
        target = first
        while target in table:
            assert target not in trail, (name, table)
            trail.add(target)
            target = table[target]
        table[name] = target
    return [naming.rename(f, table) for f in forms], changes, sorted(flags)
