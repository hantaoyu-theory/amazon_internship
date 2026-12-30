"""Subject and clause readings for non-name-led ProverGen sentences.

The TSV columns are English, subject (x for everyone, * when the type
restriction is implicit), antecedent if present, consequent, extra flags (- if absent).
Fields contain predicate phrases, never query labels. In the explicit
readings & | ^ denote conjunction, disjunction and exclusive disjunction,
! excludes a conjunction, = marks a single unsplit predicate, and ~ marks
a non-assertion about whether two propositions necessarily co-occur.
"""

import re
from functools import lru_cache
from pathlib import Path

from .provergen_terms import atom, person


@lru_cache(maxsize=1)
def _readings():
    table = {}
    for row in Path(__file__).with_suffix(".tsv").read_text().splitlines():
        sentence, subject, condition, claim, flags = row.split("\t")
        assert sentence not in table
        table[sentence] = subject, condition, claim, flags
    return table


# Bare habituals and modals are read as categorical in this benchmark.
_PREFIX = re.compile(
    r"^(?:(?:they|she|he|it|the creature|the horse|one|also|then|both|"
    r"typically|generally|often|always|sometimes|inevitably|usually|frequently|"
    r"naturally|ultimately|likely to|likely|regularly|universally|constantly|"
    r"is|are|was|were|will|should|would|must|can|may|could|might|be|being|"
    r"considered to be|said to be|considered to|said to|described as|classified as|considered|"
    r"able to|capable of|more likely to|tend to|tends to|"
    r"someone who|a person who|those who|the ones who|one that|"
    r"has the potential to|have the potential to|have the ability to|"
    r"has the ability to|the case that) )+"
)


def _clean(p):
    p = _PREFIX.sub("", p.strip(" ,;"))
    return re.sub(r"^(?:with|having) ", "have ", p)


def _clause(phrase, subject, flags):
    if phrase.startswith("="):
        return atom(phrase[1:], subject)
    if phrase.startswith("~"):
        flags.append("unsupported_modality")
        # No truth-functional constraint follows from non-necessity.
        f = _clause(phrase[1:], subject, flags)
        return f"({f}) ∨ ¬({f})"
    if phrase.startswith("!"):
        return "¬(" + _clause(phrase[1:], subject, flags) + ")"
    for delim, op in (("|", "∨"), ("^", "⊕"), ("&", "∧")):
        if delim in phrase:
            return f" {op} ".join(
                "(" + _clause(part, subject, flags) + ")"
                for part in phrase.split(delim)
            )

    p = _clean(phrase).replace("and/or", "or")
    either = "either " in p
    op = "∨"
    # Detect restrictive tails before dropping concessive and inclusive tails.
    if re.search(
        r"\(but not both\)|[,;] (?:but |as |yet )?(?![^,;]*(?:necessar|always|requirement|not all|probably|may not))"
        r"(?:[^,;]*?(?:not|never|n't) (?:[^,;]+? )?both|[^,;]*?(?<!not )mutually exclusive|"
        r"[^,;]*?one or the other exclusively)",
        p,
    ):
        op = "⊕"
    elif either and not re.search(r"\bboth\b|necessarily|not mutually exclusive", p):
        flags.append("ambiguous_either")
    p = re.split(
        r" \((?:or|but not) both\)|[,;] (?:but |as |yet |though |although |"
        r"however|(?:and |or )?[^,;]*?\bboth\b|or (?:often|ideally),|"
        r"and (?:often|these) |(?:she|he|it|they) cannot )",
        p,
    )[0]
    if "," in p and " or " not in p:
        p = p.replace(", ", " or ", 1)
    if " or " in p:
        prefix, _, body = p.partition("either ")
        if not body:
            body, prefix = p, ""
        parts = body.split(" or ")
        if len(parts) != 2:
            flags.append("compound_choice")
        return f" {op} ".join(atom(prefix + _clean(part), subject) for part in parts)
    parts = p.split(" and ")
    if len(parts) > 2:
        flags.append("compound_conjunction")
    return " ∧ ".join(atom(_clean(part), subject) for part in parts)


def general(s: str) -> tuple[str, list[str]] | None:
    """Compile a sentence reading into the universal unary solver fragment."""
    reading = _readings().get(s.strip())
    if reading is None:
        return None
    name, condition, claim, extra = reading
    universal = name in {"x", "*"}
    owner, _, role = name.partition("'s ")
    subject = "x" if universal else person(owner)
    flags = [] if extra == "-" else extra.split()
    if re.search(
        r"\b(?:likely|may|might|probably|typically|generally|tends? to)\b(?![^,]*(?:both|neither))",
        s,
    ):
        flags.append("modal_approximation")
    if name == "*":
        flags.append("implicit_domain")
    rhs = _clause(claim, subject, flags)
    if condition:
        lhs = _clause(condition, subject, flags)
        rhs = f"({lhs}) → ({rhs})"
    if role:
        # Match owner-qualified properties in the name-led and If rules.
        flags.append("role_subject")
        rhs = re.sub(r"\b(?=[a-z]\w*\()", role + "_", rhs)
    formula = f"∀x ({rhs})" if universal else rhs
    return formula, list(dict.fromkeys(flags))
