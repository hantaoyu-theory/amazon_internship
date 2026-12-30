"""Exact classical entailment for the function-free universal relational fragment.
Ground over all named constants. No equality, no existential, query is ground.
Satisfiable ground instances give a model over distinct constants; the other
direction follows by instantiation, even without a unique names assumption.
"""

import itertools
import re
from functools import lru_cache

from pysat.solvers import Solver

TOKEN = re.compile(r"\s*([A-Za-z_][A-Za-z0-9_]*|[(),¬∧∨⊕→↔∀])")
NAME = re.compile("[a-zA-Z_][a-zA-Z0-9_]*")
OPS = {"↔": 1, "→": 2, "∨": 3, "⊕": 3, "∧": 4}


class Parser:
    def __init__(self, s):
        self.tokens = []
        s = s.strip()
        pos = 0
        while pos < len(s):
            m = TOKEN.match(s, pos)
            if not m:
                raise ValueError("unrecognized character " + repr(s[pos]))
            self.tokens.append(m[1])
            pos = m.end()
        self.i = 0

    def peek(self):
        return self.tokens[self.i] if self.i < len(self.tokens) else ""

    def pop(self):
        t = self.peek()
        if not t:
            raise ValueError("unexpected end")
        self.i += 1
        return t

    def expect(self, t):
        if self.pop() != t:
            raise ValueError("expected " + t)

    def name(self):
        t = self.pop()
        if not NAME.fullmatch(t):
            raise ValueError("identifier")
        return t

    def atom(self):
        if self.peek() == "¬":
            self.pop()
            return ("¬", self.atom())
        if self.peek() == "(":
            self.pop()
            a = self.expr(1)
            self.expect(")")
            return a
        p = self.name()
        self.expect("(")
        args = [self.name()]
        if self.peek() == ",":
            self.pop()
            args.append(self.name())
        self.expect(")")
        return ("pred", p, tuple(args))

    def expr(self, minimum):
        a = self.atom()
        while OPS.get(self.peek(), 0) >= minimum:
            op = self.pop()
            a = (op, a, self.expr(OPS[op] + int(op != "→")))
        return a


@lru_cache(maxsize=60000)
def parse(s):
    p = Parser(s)
    vs = []
    while p.peek() == "∀":
        p.pop()
        v = p.name()
        if v not in ("x", "y", "z") or v in vs:
            raise ValueError("bad binder")
        vs.append(v)
    if vs and p.peek() != "(":
        raise ValueError("quantifier scope")
    if vs:
        p.expect("(")
    a = p.expr(1)
    if vs:
        p.expect(")")
    if p.peek():
        raise ValueError("malformed")
    return tuple(vs), a


def leaves(a):
    if a[0] == "pred":
        yield a
    else:
        for x in a[1:]:
            yield from leaves(x)


def solve(prem, questions):
    if not (0 < len(prem) <= 128 and questions):
        raise ValueError("formula count")
    const = set()
    arity = {}
    asts = []
    for i, f in enumerate([*prem, *questions]):
        vs, a = parse(f)
        if i >= len(prem) and vs:
            raise ValueError("quantified query")
        names = set()
        for _, p, args in leaves(a):
            if arity.setdefault(p, len(args)) != len(args):
                raise ValueError("arity mismatch")
            names.update(args)
        if set(vs) != names.intersection({"x", "y", "z"}):
            raise ValueError("free or unused variable")
        const.update(names.difference(vs))
        asts.append((vs, a))
    if not const or sum(len(const) ** len(vs) for vs, _ in asts) > 10000:
        raise ValueError("grounding limit")
    cnf = []
    symbols = {}

    def id_of(key):
        return symbols.setdefault(key, len(symbols) + 1)

    def emit(a, env):
        op = a[0]
        if op == "pred":
            return id_of((op, a[1], tuple(env.get(x, x) for x in a[2])))
        u = emit(a[1], env)
        if op == "¬":
            return -u
        v = emit(a[2], env)
        if op == "→":
            u = -u
            op = "∨"
        if op == "↔":
            u = -u
            op = "⊕"
        key = (op, u, v)
        if key in symbols:
            return symbols[key]
        t = id_of(key)
        if op == "∨":
            cnf.extend([[-u, t], [-v, t], [u, v, -t]])
        elif op == "∧":
            cnf.extend([[u, -t], [v, -t], [-u, -v, t]])
        elif op == "⊕":
            cnf.extend([[u, v, -t], [-u, -v, -t], [u, -v, t], [-u, v, t]])
        else:
            raise ValueError(op)
        return t

    for vs, a in asts[: len(prem)]:
        for subst in itertools.product(sorted(const), repeat=len(vs)):
            cnf.append([emit(a, dict(zip(vs, subst)))])
    q = [emit(a, {}) for vs, a in asts[len(prem) :]]
    with Solver(name="g3", bootstrap_with=cnf) as s:
        if not s.solve():
            return ["Inconsistent"] * len(q)
        return [
            "True"
            if not s.solve(assumptions=[-x])
            else "False"
            if not s.solve(assumptions=[x])
            else "Unknown"
            for x in q
        ]


def verdict(prem, q):
    try:
        return solve(prem, [q])[0]
    except (ValueError, RecursionError, TypeError):
        return "Invalid"


def signed_literal(a):
    neg = a[0] == "¬"
    if neg:
        a = a[1]
    if a[0] != "pred":
        raise ValueError("expected signed literal")
    return neg, a[1], a[2]


def conjunction(a):
    if a[0] == "∧":
        return conjunction(a[1]) + conjunction(a[2])
    return [signed_literal(a)]


def proofwriter(prem, queries):
    """ProofWriter open-world entailment with explicit positive and negative facts."""
    if not 0 < len(prem) <= 128:
        raise ValueError("formula count")
    arities = {}
    known = set()
    clauses = []
    atoms = []
    constants = set()
    for i, s in enumerate([*prem, *queries]):
        vs, a = parse(s)
        if len(vs) > 1:
            raise ValueError("expected at most one variable")
        if a[0] == "→":
            if i >= len(prem):
                raise ValueError("query must be ground")
            b = conjunction(a[1])
            h = signed_literal(a[2])
        else:
            b = []
            h = signed_literal(a)
        names = set()
        for neg, p, args in b + [h]:
            if arities.setdefault(p, len(args)) != len(args):
                raise ValueError("arity")
            names.update(args)
        if names.intersection({"x", "y", "z"}) != set(vs):
            raise ValueError("free or unused variable")
        if vs and not any(vs[0] in t[2] for t in b):
            raise ValueError("unsafe rule")
        constants.update(names.difference(vs))
        if i >= len(prem):
            atoms.append(h)
        elif b:
            clauses.append((vs, b, h))
        else:
            known.add(h)

    def subst(a, v, c):
        neg, p, args = a
        return neg, p, tuple(c if x == v else x for x in args)

    def opposite(a):
        return not a[0], a[1], a[2]

    ground = []
    for vs, b, h in clauses:
        if vs:
            for c in constants:
                ground.append(([subst(x, vs[0], c) for x in b], subst(h, vs[0], c)))
        else:
            ground.append((b, h))
    while True:
        n = len(known)
        for b, h in ground:
            if all(t in known for t in b):
                known.add(h)
        if len(known) == n:
            break
    if any(opposite(t) in known for t in known):
        return ["Inconsistent"] * len(atoms)
    return [
        "True" if a in known else "False" if opposite(a) in known else "Unknown"
        for a in atoms
    ]


def execute(dataset, prem, q):
    try:
        fn = proofwriter if dataset.startswith("proofwriter") else solve
        return fn(prem, [q])[0]
    except (ValueError, TypeError, RecursionError, IndexError):
        return "Invalid"
