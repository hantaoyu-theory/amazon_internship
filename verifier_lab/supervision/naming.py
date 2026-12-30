"""A fixed spelling convention. Only predicate tokens may be rewritten."""

import re
from collections import Counter
from functools import lru_cache

from .benchmark import SETS, decode
from .solver import leaves, parse

VERSION = "base-verb-v2"
# First-word inflection only. Preserve singular s-endings, pronouns, past tense
# and nonverbal compound heads. This is an orthographic rule, not a synonym map.
KEEP = frozenset(
    [
        "as",
        "his",
        "its",
        "was",
        "this",
        "hers",
        "ours",
        "theirs",
        "themselves",
        "thus",
        "always",
        "sometimes",
        "perhaps",
        "news",
        "series",
        "species",
        "gas",
        "plus",
        "bias",
        "alias",
        "ethics",
        "physics",
        "politics",
        "economics",
        "mathematics",
        "sports",
        "arts",
        "habits",
        "hands",
        "divers",
        "experts",
        "eyes",
        "wings",
        "bits",
        "things",
    ]
)
IRREGULAR = {
    "has": "have",
    "does": "do",
    "goes": "go",
    "undergoes": "undergo",
    "lies": "lie",
    "dies": "die",
    "ties": "tie",
    "focuses": "focus",
    "analyses": "analyze",
    "buzzes": "buzz",
}
PW = {
    "sees": "see",
    "visits": "visit",
    "eats": "eat",
    "chases": "chase",
    "likes": "like",
    "needs": "need",
}
TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?=\s*\()")


def base(verb):
    if verb in IRREGULAR:
        return IRREGULAR[verb]
    if (
        verb in KEEP
        or len(verb) <= 2
        or not verb.endswith("s")
        or verb.endswith(("us", "ss", "is"))
    ):
        return verb
    if verb.endswith("ies"):
        return verb[:-3] + "y"
    if verb.endswith(("sses", "shes", "ches", "xes")):
        return verb[:-2]
    return verb[:-1]


@lru_cache(maxsize=65536)
def canonical(ds, name):
    if ds not in SETS:
        raise ValueError(ds)
    pieces = [s for s in name.lower().split("_") if s]
    if not pieces:
        return name
    while len(pieces) > 1 and pieces[0] in {"is", "be", "are", "a", "an", "the"}:
        pieces.pop(0)
    if ds == "proverqa":
        pieces = [
            base(pieces[0]),
            *[
                s
                for i, s in enumerate(pieces[1:], 1)
                if i == len(pieces) - 1 or s not in {"a", "an", "the"}
            ],
        ]
    elif ds == "proofwriter":
        pieces[0] = PW.get(pieces[0], pieces[0])
    elif len(pieces) == 1 and pieces[0].endswith("puses"):
        pieces[0] = pieces[0][:-2]
    result = "_".join(pieces)
    return result if result[0].isalpha() else name


def symbols(lines):
    return {p for f in lines for _, p, _ in leaves(parse(f)[1])}


def mapping(ds, names):
    """Leave ambiguous classes apart. Never collapse two symbols in one world."""
    proposed = {name: canonical(ds, name) for name in names}
    counts = Counter(proposed.values())
    blocked = {n for n in counts if counts[n] > 1}
    result = {k: v for k, v in proposed.items() if k != v and v not in blocked}
    assert len({result.get(p, p) for p in names}) == len(names)
    assert all(canonical(ds, v) == v for v in result.values())
    return result, blocked


def rename(text, table):
    return TOKEN.sub(lambda m: table.get(m.group(), m.group()), text) if table else text


@lru_cache(maxsize=8192)
def clean_text(ds, text):
    try:
        p, q = decode(text)
        table, _ = mapping(ds, symbols([*p, q]))
    except (ValueError, RecursionError, IndexError):
        # Leave malformed translations for the original checker to reject.
        return text
    return rename(text, table)
