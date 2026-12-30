"""Reuse documented English judgments across exact clause and formula recurrences."""

import csv
import json
from functools import lru_cache
from pathlib import Path

from supervision import benchmark, naming, solver


@lru_cache(maxsize=40000)
def formulas(text):
    ps, q = benchmark.decode(naming.clean_text("proverqa", text))
    return ps + [q]


@lru_cache(maxsize=40000)
def unit(text):
    def tree(a):
        op = a[0]
        if op == "pred":
            return a
        children = [tree(t) for t in a[1:]]
        if op in ("∧", "∨", "⊕", "↔"):
            children.sort()
        return (op, *children)

    vs, expr = solver.parse(text)
    return vs, tree(expr)


@lru_cache(maxsize=40000)
def normal(text):
    fs = formulas(text)
    return tuple(sorted({unit(p) for p in fs[:-1]})), unit(fs[-1])


WITNESSES = Path(__file__).with_name("substitution_clauses.tsv")


@lru_cache(maxsize=1)
def universals():
    """An English generalization checked for each of 95 development prompts."""
    source = Path("data/proverqa_expanded_v1/dev/alignment.jsonl")
    english = {
        q["id"]: q["claims"] for q in map(json.loads, source.read_text().splitlines())
    }
    bank = {}
    with Path(__file__).with_name("substitution_universals.tsv").open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            uid, j = row["id"], int(row["premise"])
            assert row["english"] == english[uid][j - 1] and uid not in bank
            bank[uid] = (j, row["english"])
    assert len(bank) == 95
    return bank


def missing_universal(row):
    """Only applied to parseable outputs. Ground statements cannot express these generalizations."""
    claim = universals().get(row["id"])
    if claim and row["prediction"] != "Invalid":
        ps, _ = benchmark.decode(row["text"])
        if not any(solver.parse(p)[0] for p in ps):
            j, english = claim
            return f"P{j} states a general rule, “{english}” Every generated premise is about particular individuals."


def known_errors():
    results = {}
    if WITNESSES.exists():
        with WITNESSES.open() as f:
            for row in csv.DictReader(f, delimiter="\t"):
                k = (
                    row["id"],
                    int(row["length"]),
                    int(row["line"]),
                    unit(row["formula"]),
                )
                results[k] = row["reading_note"]
    return results


def witness(r, known):
    fs = formulas(r["text"])
    for j, f in enumerate(fs, 1):
        note = known.get((r["id"], len(fs), j, unit(f)))
        if note:
            return note
