"""Classical formula equivalence. The checker is independent of the review data."""

import z3

from .solver import parse

D = z3.DeclareSort("Entity")


def formula(text, names, *, signed=False):
    """Use disjoint positive and negative predicates for validated signed Horn rules."""
    bound, ast = parse(text)
    variables = {v: z3.Const("var_" + v, D) for v in bound}

    def encode(a, negative=False):
        op = a[0]
        if op == "pred":
            _, symbol, terms = a
            prefix = ("neg_" if negative else "pos_") if signed else "p_"
            pred = z3.Function(
                prefix + names.get(symbol, symbol), *[D for _ in terms], z3.BoolSort()
            )
            return pred(
                *[
                    variables[t]
                    if t in variables
                    else z3.Const("c_" + names.get(t, t), D)
                    for t in terms
                ]
            )
        if op == "¬":
            if signed:
                if a[1][0] != "pred":
                    raise ValueError(
                        "expected explicit negation of a ground atom or rule literal"
                    )
                return encode(a[1], True)
            return z3.Not(encode(a[1]))
        left, right = encode(a[1]), encode(a[2])
        return {
            "∧": z3.And,
            "∨": z3.Or,
            "⊕": z3.Xor,
            "→": z3.Implies,
            "↔": lambda a, b: a == b,
        }[op](left, right)

    expr = encode(ast)
    return z3.ForAll(list(variables.values()), expr) if bound else expr


def equivalent(a, b):
    if a.eq(b):
        return True
    checker = z3.Solver()
    checker.set(timeout=4000)
    checker.add(z3.Xor(a, b))
    result = checker.check()
    if result == z3.unknown:
        raise ValueError(f"Undecided comparison: {a} vs {b}")
    return result == z3.unsat
