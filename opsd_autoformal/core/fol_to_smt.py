"""
Deterministic FOL -> SMT-LIB converter for FOLIO-style first-order logic.

The conversion itself is a plain recursive-descent parse + pretty-print (no model). The
ONLY hard parts are (a) harvesting declarations (sorts/consts/predicates with arities) and
(b) distinguishing bound variables from constants — both deterministic. What it CANNOT fix
is malformed gold annotations (typos, unbalanced parens, inconsistent predicate names),
which is the real limit, not the algorithm.

Grammar (precedence low->high): <-> , -> , xor , or , and , not , quantifier , atom.
Symbols handled: ∀ ∃ ∧ ∨ ¬ → ↔ ⊕ ⊻ ⊃ and ascii fallbacks.
"""
import re

SYM = {"∀": "forall", "∃": "exists", "∧": "and", "∨": "or", "¬": "not",
       "→": "->", "↔": "<->", "⊕": "xor", "⊻": "xor", "⊃": "->", "⇒": "->", "⇔": "<->"}

# Predicates live in a namespace disjoint from consts/funcs so a symbol reused as BOTH an
# individual and a type (e.g. ProntoQA's `bright(impus)` alongside `∀x (impus(x) → ...)`)
# does not double-declare and crash Z3. Semantics-preserving: it only renames the SMT symbol,
# and a name can no longer be simultaneously an Entity const and a Bool predicate — which is
# exactly the (unsatisfiable-declaration) collision we want to avoid, not a real FOL constraint.
_PRED_PREFIX = "P$"


def _tokenize(s):
    # Constant-name sanitization (semantics-preserving: only renames constants whose surface form
    # carries non-FOL punctuation). Recovers well-formed FOL the tokenizer would otherwise split:
    #   "Stranger Things" -> Stranger_Things ;  Gould's -> Goulds ;  company-building -> company_building
    # FOL operators/structure are untouched, and "->" is safe (hyphen rule needs alnum on both sides).
    # ProverQA/PW gold use clean single-token names, so this is a no-op there (validated: 0 verdict changes).
    s = re.sub(r'"([^"]+)"', lambda m: re.sub(r'\s+', '_', m.group(1).strip()), s)
    s = re.sub(r"([A-Za-z])'", r"\1", s)
    s = re.sub(r"([A-Za-z0-9])-([A-Za-z0-9])", r"\1_\2", s)
    for k, v in SYM.items():
        s = s.replace(k, f" {v} " if v not in ("forall", "exists") else f" {v} ")
    # normalize multi-char ascii ops
    s = s.replace("<->", " <-> ").replace("->", " -> ")
    # treat [ ] and { } as grouping equivalent to ( ) — models often write ∀x [ ... ]
    s = s.replace("[", "(").replace("]", ")").replace("{", "(").replace("}", ")")
    # normalize inequality/equality surface forms BEFORE tokenizing (Zebra CSP FOL uses '='/'!=/≠')
    s = s.replace("≠", " != ").replace("\\neq", " != ")
    # tokens: identifiers, multi-char ops, grouping, AND equality/inequality (additive — pre-existing
    # ProverQA/etc. FOL contains no '=' so this never changes their tokenization).
    toks = re.findall(r"[A-Za-z_]\w*|<->|->|!=|=|[(),]", s)
    return toks


class P:
    def __init__(self, toks):
        self.t = toks; self.i = 0

    def peek(self): return self.t[self.i] if self.i < len(self.t) else None
    def next(self):
        x = self.peek(); self.i += 1; return x
    def eat(self, x):
        if self.peek() != x:
            raise ValueError(f"expected {x!r} got {self.peek()!r} at {self.i}")
        self.i += 1

    # iff (lowest)
    def parse(self):
        node = self.imp()
        while self.peek() == "<->":
            self.next(); node = ("<->", node, self.imp())
        return node

    def imp(self):
        node = self.disj_xor()
        if self.peek() == "->":          # right-assoc
            self.next(); node = ("->", node, self.imp())
        return node

    def disj_xor(self):
        node = self.conj()
        while self.peek() in ("or", "xor"):
            op = self.next(); node = (op, node, self.conj())
        return node

    def conj(self):
        node = self.unary()
        while self.peek() == "and":
            self.next(); node = ("and", node, self.unary())
        return node

    def unary(self):
        if self.peek() == "not":
            self.next(); return ("not", self.unary())
        if self.peek() in ("forall", "exists"):
            q = self.next()
            vs = []
            # Quantifier variables are the identifier tokens immediately after ∀/∃, e.g. "∀x", "∀X",
            # "∀x y", "∀X,Y". Accept ANY identifier (upper OR lower case) — ProofWriter/model style uses
            # uppercase vars (∀X). Stop at the body's opening "(" or any operator/paren. Skip optional
            # commas between vars (∀X,Y). (Was lowercase-only [a-z_]\w* → uppercase ∀X bound 0 vars →
            # parser desync "expected ')' got '->'" on every quantified rule; the fol_to_smt ValueError bug.)
            # Greedily consume the quantifier's variable identifiers until the (parenthesized) body's "(".
            # Accept UPPER or lower case (∀X and ∀x) — was lowercase-only [a-z_]\w*, so uppercase ∀X bound
            # 0 vars → parser desync "expected ')' got '->'" on every quantified rule (the fol_to_smt bug
            # that silently zero-scored ~15-56/300 base outputs). Skip commas for ∀X,Y form.
            pos = []
            while re.fullmatch(r"[A-Za-z_]\w*", self.peek() or "") and self.peek() not in (
                    "forall", "exists", "not", "and", "or", "xor"):
                pos.append(self.i); vs.append(self.next())
                if self.peek() == ",":       # allow ∀X,Y / ∃x,y
                    self.next()
            # Backtracking body parse: the greedy var-consumer above swallows an UNPARENTHESIZED
            # predicate body (e.g. "∃y P(x,y)" -> P eaten as a var, then "(x,y)" fails to parse). If
            # the body parse raises, give back the last "var" as the body predicate and retry. This
            # PRESERVES space-multivar "∀x y (φ)" (parses on the first try, no backtrack) and RECOVERS
            # unparenthesized predicate bodies. Semantics-preserving: only fires on an otherwise-raising
            # parse, and each retry strictly shrinks the bound-var list.
            while True:
                try:
                    body = self.unary(); break
                except ValueError:
                    if not vs: raise
                    self.i = pos.pop(); vs.pop()
            node = body
            for v in reversed(vs):
                node = (q, v, node)
            return node
        if self.peek() == "(":
            self.next(); node = self.parse(); self.eat(")"); return node
        return self.atom()

    def atom(self):
        # EQUALITY (additive, for CSP/Zebra FOL): parse a term first; if the next token is '='/'!=',
        # build an (in)equality atom over two terms. Otherwise fall through to the predicate/atom path.
        # Pre-existing predicate-logic FOL has no '=' token, so this branch never fires for it (Δ=0).
        save = self.i
        if self._is_term_start():
            lhs = self.term()
            if self.peek() in ("=", "!="):
                op = self.next(); rhs = self.term()
                node = ("eq", lhs, rhs)
                return ("not", node) if op == "!=" else node
            self.i = save   # not an equality — rewind and parse as a normal atom below
        name = self.next()
        if name is None or name in (",", ")", "(", "=", "!="):
            raise ValueError(f"expected predicate/atom got {name!r} at {self.i}")
        if self.peek() == "(":
            self.next(); args = [self.term()]
            while self.peek() == ",":
                self.next(); args.append(self.term())
            self.eat(")")
            return ("app", name, args)
        return ("app", name, [])     # nullary predicate / propositional atom

    def _is_term_start(self):
        # a term begins with an identifier (const/var/func name); guard the equality lookahead
        t = self.peek()
        return t is not None and re.fullmatch(r"[A-Za-z_]\w*", t) is not None

    def term(self):
        name = self.next()
        if name is None or name in (",", ")", "("):
            raise ValueError(f"expected term got {name!r} at {self.i}")
        if self.peek() == "(":
            self.next(); args = [self.term()]
            while self.peek() == ",":
                self.next(); args.append(self.term())
            self.eat(")")
            return ("fapp", name, args)
        return ("var", name)


# ---- declaration harvest + render ----
def _collect(node, bound, preds, funcs, consts):
    t = node[0]
    if t in ("forall", "exists"):
        _, v, body = node
        _collect(body, bound | {v}, preds, funcs, consts)
    elif t in ("and", "or", "xor", "->", "<->"):
        _collect(node[1], bound, preds, funcs, consts)
        _collect(node[2], bound, preds, funcs, consts)
    elif t == "not":
        _collect(node[1], bound, preds, funcs, consts)
    elif t == "app":
        _, name, args = node
        preds[name] = max(preds.get(name, 0), len(args))
        for a in args:
            _collect_term(a, bound, funcs, consts)
    elif t == "eq":
        _collect_term(node[1], bound, funcs, consts)
        _collect_term(node[2], bound, funcs, consts)


def _collect_term(node, bound, funcs, consts):
    if node[0] == "var":
        if node[1] not in bound:
            consts.add(node[1])
    elif node[0] == "fapp":
        _, name, args = node
        funcs[name] = max(funcs.get(name, 0), len(args))
        for a in args:
            _collect_term(a, bound, funcs, consts)


def _render(node):
    t = node[0]
    if t in ("forall", "exists"):
        _, v, body = node
        return f"({t} (({v} Entity)) {_render(body)})"
    if t == "<->":
        return f"(= {_render(node[1])} {_render(node[2])})"
    if t == "->":
        return f"(=> {_render(node[1])} {_render(node[2])})"
    if t in ("and", "or", "xor"):
        return f"({t} {_render(node[1])} {_render(node[2])})"
    if t == "not":
        return f"(not {_render(node[1])})"
    if t == "app":
        _, name, args = node
        name = _PRED_PREFIX + name          # predicates live in a namespace disjoint from consts/funcs
        return f"({name} {' '.join(_render_term(a) for a in args)})" if args else f"{name}"
    raise ValueError(t)


def _render_term(node):
    if node[0] == "var":
        return node[1]
    _, name, args = node
    return f"({name} {' '.join(_render_term(a) for a in args)})" if args else name


def fol_to_smt(premise_fols, conclusion_fol):
    """premise_fols: list of FOL strings; conclusion_fol: one FOL string.
    Returns (theory_smt, conclusion_assert) ready for verdict(). Raises on malformed input."""
    asts = [P(_tokenize(f)).parse() for f in premise_fols if f.strip()]
    cast = P(_tokenize(conclusion_fol)).parse()
    preds, funcs, consts = {}, {}, set()
    for a in asts + [cast]:
        _collect(a, set(), preds, funcs, consts)
    # nullary "predicates" with 0 args that are lowercase are really consts; keep uppercase as Bool props
    decls = ["(declare-sort Entity 0)"]
    for c in sorted(consts):
        decls.append(f"(declare-const {c} Entity)")
    for f, ar in sorted(funcs.items()):
        decls.append(f"(declare-fun {f} ({' '.join(['Entity']*ar)}) Entity)")
    for p, ar in sorted(preds.items()):
        decls.append(f"(declare-fun {_PRED_PREFIX}{p} ({' '.join(['Entity']*ar)}) Bool)")
    theory = "\n".join(decls) + "\n" + "\n".join(f"(assert {_render(a)})" for a in asts)
    concl = f"(assert {_render(cast)})"
    return theory, concl
