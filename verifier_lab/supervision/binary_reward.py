"""Binary ordered logical equivalence under a fixed vocabulary, with no verdict input."""

from functools import lru_cache

import z3

from .benchmark import SETS, decode
from .equivalence import formula
from .solver import conjunction, leaves, parse, signed_literal

VERSION = "ordered-z3-fixed-signature-v1"
TIMEOUT_MS = 4000


@lru_cache(maxsize=8192)
def expression(line, signed):
    return formula(line, {}, signed=signed)


@lru_cache(maxsize=1024)
def document(ds, text):
    if ds not in SETS:
        raise ValueError(ds)
    p, q = decode(text)
    arity = {}
    signed = ds == "proofwriter"
    result = []
    for i, line in enumerate([*p, q]):
        bound, ast = parse(line)
        query = i == len(p)
        if query and bound:
            raise ValueError("expected ground query")
        variables = set()
        for _, name, terms in leaves(ast):
            if arity.setdefault(name, len(terms)) != len(terms):
                raise ValueError("inconsistent predicate arity")
            variables.update(t for t in terms if t in ("x", "y", "z"))
        if variables != set(bound):
            raise ValueError("free or unused variable")
        if signed:
            if len(bound) > 1:
                raise ValueError("ProofWriter has at most one bound variable")
            if ast[0] == "→" and not query:
                body = conjunction(ast[1])
                signed_literal(ast[2])
                if bound and not any(bound[0] in args for _, _, args in body):
                    raise ValueError("unsafe rule")
            else:
                signed_literal(ast)
                if bound:
                    raise ValueError("expected ground fact")
        result.append(expression(line, signed))
    return tuple(result)


@lru_cache(maxsize=4096)
def check(ds, reference, text):
    """Return a binary reward and a reason. A solver failure stops the run."""
    gold = document(ds, reference)
    try:
        predicted = document(ds, text)
    except (ValueError, RecursionError, IndexError):
        return 0, "invalid"
    if len(predicted) != len(gold):
        return 0, "length"
    # Exists an interpretation in which ANY aligned statement differs?
    # Each XOR is independent of the other premises, including for the query.
    solver = z3.Solver()
    solver.set(timeout=TIMEOUT_MS)
    solver.add(z3.Or([z3.Xor(a, b) for a, b in zip(gold, predicted, strict=True)]))
    result = solver.check()
    if result == z3.unknown:
        raise RuntimeError(f"Unresolved FOL comparison: {solver.reason_unknown()}")
    return (1, "equivalent") if result == z3.unsat else (0, "counterexample")
