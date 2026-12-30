"""Grade the ordered translation with one gold FOL document. No learned judge."""

from collections import defaultdict
from functools import lru_cache

from .benchmark import decode
from .equivalence import equivalent, formula
from .solver import conjunction, leaves, parse, signed_literal

VERDICTS = ("True", "False", "Unknown")


def aliases(reference, candidate):
    """One partial bijection. Keep shared predicate names and all constants fixed.

    Pair two otherwise unshared symbols only when both are unique at their
    arity and multiset of line numbers. Ambiguous pairs remain unmatched.
    """

    def signatures(lines):
        uses = defaultdict(list)
        for i, text in enumerate(lines):
            for _, symbol, terms in leaves(parse(text)[1]):
                uses[symbol].append((i if i < len(lines) - 1 else -1, len(terms)))
        return uses

    left, right = signatures(reference), signatures(candidate)

    def index(a, b):
        by_signature = defaultdict(list)
        for key in a.keys() - b.keys():
            by_signature[tuple(a[key])].append(key)
        return by_signature

    gold, guess = index(left, right), index(right, left)
    return {
        guess[s][0]: gold[s][0]
        for s in gold.keys() & guess.keys()
        if len(gold[s]) == len(guess[s]) == 1
    }


def forward_rule(text, names):
    # Explicit signed facts, conjunct order irrelevant, no contraposition.
    variables, ast = parse(text)

    def literal(term):
        negative, symbol, args = term
        return (
            negative,
            names.get(symbol, symbol),
            tuple("x" if v in variables else v for v in args),
        )

    if ast[0] == "→":
        return frozenset(map(literal, conjunction(ast[1]))), literal(
            signed_literal(ast[2])
        )
    return frozenset(), literal(signed_literal(ast))


def same(ds, ref, guess, names):
    if ref == guess:
        return True
    if ds == "proofwriter":
        return forward_rule(ref, {}) == forward_rule(guess, names)
    return equivalent(formula(ref, {}), formula(guess, names))


@lru_cache(maxsize=4096)
def line_credit(ds, reference, text):
    """Compare premises individually, then the query. Penalize omissions and extras."""
    p, q = decode(reference)
    a, b = decode(text)
    names = aliases([*p, q], [*a, b])
    count = sum(same(ds, u, v, names) for u, v in zip(p, a))
    count += int(same(ds, q, b, names))
    return count / (max(len(p), len(a)) + 1)


def score(ds, reference, verdict, text, prediction):
    """Keep the verdict as the primary criterion and break ties with line credit."""
    if prediction not in VERDICTS:
        return 0.0
    return 0.5 * (int(prediction == verdict) + line_credit(ds, reference, text))
