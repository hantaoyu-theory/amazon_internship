"""Compile the two controlled English grammars independently of the reference FOL.

Accept a translation automatically only when all assertions and the query match
the source grammar. Disagreements go to the reviewer, including alternate aliases.
"""

import re
from functools import lru_cache

from supervision import benchmark, naming, solver

VERBS = ("visit", "see", "chase", "eat", "like", "need")
ATTRS = {
    "furry",
    "nice",
    "smart",
    "young",
    "green",
    "big",
    "round",
    "red",
    "quiet",
    "white",
    "rough",
    "blue",
    "cold",
    "kind",
}


def rule(conditions, result, variable):
    body = " ∧ ".join(conditions)
    if len(conditions) > 1:
        body = "(" + body + ")"
    expr = f"{body} → {result}"
    return f"∀x ({expr})" if variable else expr


def pronto(s):
    # Singular subjects without a determiner name an individual.
    lhs, cop, rhs = re.split(" (is|are) ", s)

    def kind(w):
        w = w.lower()
        return w[:-2] if w.endswith("puses") else w

    pred = kind(rhs.split()[-1])
    assert rhs.split()[:-1] in ([], ["a"], ["an"], ["not"], ["not", "a"], ["not", "an"])
    pred = ("¬" if rhs.startswith("not ") else "") + pred
    if cop == "are" or lhs.startswith(("Each ", "Every ")):
        return rule([kind(lhs.split()[-1]) + "(x)"], pred + "(x)", True)
    assert len(lhs.split()) == 1
    return f"{pred}({lhs})"


def proof(s):
    text = s.lower().replace("the ", "").replace("bald eagle", "baldeagle")

    def name(a):
        if a in ("something", "someone", "it", "they"):
            return "x"
        return "BaldEagle" if a == "baldeagle" else a.title()

    def atom(a, default=None):
        w = a.split()
        if default is not None and (
            w[-1] in ATTRS and len(w) <= 2 or w[0] in VERBS or w[0] in naming.PW
        ):
            w = ["it"] + (["is"] if w[-1] in ATTRS else []) + w
        who = name(w[0])
        sign = "¬" if "not" in w else ""
        args = [x for x in w[1:] if x not in ("not", "does", "do")]
        if len(args) != 2:
            raise ValueError(a)
        verb, what = args
        if verb in ("is", "are"):
            assert what in ATTRS
            return f"{sign}{what}({who})"
        pred = naming.PW.get(verb, verb)
        assert pred in VERBS
        return f"{sign}{pred}({who}, {name(what)})"

    if text.startswith("if "):
        pre, post = text[3:].split(" then ")
        clauses = pre.split(" and ")
        first = clauses[0].split()[0]
        conditions = [atom(a, first if i else None) for i, a in enumerate(clauses)]
        if len(conditions) > 1 and first not in ("something", "someone"):
            assert all("(x" not in a for a in conditions)
        result = atom(post)
        return rule(conditions, result, any("(x" in a for a in [*conditions, result]))
    m = re.fullmatch("(?:all )?([a-z, ]+) (?:things|people) are (.+)", text)
    if m:
        return rule(
            [atom("something is " + a) for a in m[1].split(", ")],
            atom("it is " + m[2]),
            True,
        )
    return atom(text)


@lru_cache(maxsize=1024)
def from_english(ds, context, statement):
    assert ds in ("proofwriter", "prontoqa")
    parse = {"proofwriter": proof, "prontoqa": pronto}[ds]
    return tuple(
        parse(x) for x in context.rstrip(".").split(". ") + [statement.rstrip(".")]
    )


def agrees(ds, context, statement, text):
    target = from_english(ds, context, statement)
    try:
        pn, q = benchmark.decode(naming.clean_text(ds, text))
        return tuple(map(solver.parse, pn + [q])) == tuple(map(solver.parse, target))
    except (ValueError, RecursionError, IndexError):
        return False
