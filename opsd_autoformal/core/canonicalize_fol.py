"""
Canonicalize a ProverQA gold-FOL block into ONE standardized surface form, preserving semantics exactly.
Removes the z3-invariant syntactic FREEDOM that gold uses arbitrarily (operand order, associativity nesting,
premise order) so the OPSD teacher sees a consistent, lower-entropy target instead of 1200 arbitrary strings.

What it normalizes (semantics-preserving):
  - COMMUTATIVE operands (∧ ∨ ⊕): flatten n-ary chains, sort children by rendered string.
  - ASSOCIATIVITY: A∧(B∧C) and (A∧B)∧C both -> a single flattened+sorted ∧-chain.
  - PREMISE ORDER: sort the premise list by rendered string.
What it does NOT touch (would change meaning or is already canonical):
  - ENTITIES/constants (Alisson, Belle, ...) — carry the logic, untouched.
  - Quantifier VARIABLES — ProverQA gold already uses only `x`, so no renaming needed.
  - → and ↔ operand order (NOT commutative), ¬ scope, quantifier scope — preserved.
  - XOR kept as ⊕ (never expanded); it IS commutative so its operands get sorted.

Reuses the existing recursive-descent parser in fol_to_smt.py (P), so grammar/precedence match exactly.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fol_to_smt import _tokenize, P

_COMMUTATIVE = {"and", "or", "xor"}
_OP_SYM = {"and": "∧", "or": "∨", "xor": "⊕", "->": "→", "<->": "↔"}


def _parse(fol):
    return P(_tokenize(fol)).parse()


def _flatten(node, op):
    """Flatten a right/left-nested chain of the same commutative op into a flat operand list."""
    t = node[0]
    if t == op:
        return _flatten(node[1], op) + _flatten(node[2], op)
    return [node]


def _canon(node):
    """Return a canonicalized COPY of the AST (recursively normalized)."""
    t = node[0]
    if t in ("forall", "exists"):
        return (t, node[1], _canon(node[2]))
    if t == "not":
        return ("not", _canon(node[1]))
    if t in ("->", "<->"):
        # NOT commutative (for ->), and <-> we keep operand order too (conservative) -> just recurse
        return (t, _canon(node[1]), _canon(node[2]))
    if t in _COMMUTATIVE:
        # flatten the chain, canonicalize each operand, sort by rendered string, re-fold left
        ops = [_canon(x) for x in _flatten(node, t)]
        ops.sort(key=_render)
        folded = ops[0]
        for x in ops[1:]:
            folded = (t, folded, x)
        return folded
    # app / leaf
    return node


def _render(node):
    """Render an AST back to FOL surface syntax (∀∃∧∨¬→↔⊕). Parenthesize children of lower precedence
    so the string re-parses to the same tree. Precedence (low->high): <-> , -> , or/xor , and , not/quant/atom."""
    t = node[0]
    if t == "app":
        _, name, args = node
        if not args:
            return name
        return f"{name}({', '.join(_render_term(a) for a in args)})"
    if t == "not":
        return f"¬{_paren(node[1], 'not')}"
    if t in ("forall", "exists"):
        _, v, body = node
        q = "∀" if t == "forall" else "∃"
        return f"{q}{v} {_paren(body, t)}"
    if t in _COMMUTATIVE or t in ("->", "<->"):
        sym = _OP_SYM[t]
        return f"{_paren(node[1], t)} {sym} {_paren(node[2], t)}"
    raise ValueError(f"bad node {node!r}")


# precedence rank: higher binds tighter
_PREC = {"<->": 1, "->": 2, "or": 3, "xor": 3, "and": 4, "not": 5, "forall": 5, "exists": 5, "app": 6}


def _paren(child, parent_t):
    r = _render(child)
    cp = _PREC.get(child[0], 6)
    pp = _PREC.get(parent_t, 0)
    # parenthesize if child binds looser than parent, or equal-precedence non-associative context.
    # Be conservative: wrap whenever child precedence <= parent precedence and child is an operator.
    if child[0] in ("and", "or", "xor", "->", "<->") and cp <= pp:
        return f"({r})"
    # quantifier/not bodies: wrap operator children to preserve scope
    if parent_t in ("forall", "exists", "not") and child[0] in ("and", "or", "xor", "->", "<->"):
        return f"({r})"
    return r


def _render_term(node):
    if node[0] == "var":
        return node[1]
    if node[0] == "fapp":
        _, name, args = node
        return f"{name}({', '.join(_render_term(a) for a in args)})"
    return str(node)


def canonicalize_block(gold_prem, gold_concl):
    """Canonicalize a full gold block. Returns (premises_canonical:list[str], conclusion_canonical:str).
    Premises are individually canonicalized then SORTED; conclusion canonicalized (not sorted-in)."""
    cprem = []
    for p in gold_prem:
        cprem.append(_render(_canon(_parse(p))))
    cprem.sort()
    cconcl = _render(_canon(_parse(gold_concl)))
    return cprem, cconcl


def canonical_gold_string(gold_prem, gold_concl):
    """Rendered canonical gold block, same layout the teacher prompt uses: 'prem\\n...\\n⊢ concl'."""
    cprem, cconcl = canonicalize_block(gold_prem, gold_concl)
    return "\n".join(cprem) + f"\n⊢ {cconcl}"
