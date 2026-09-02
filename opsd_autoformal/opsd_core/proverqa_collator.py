"""
ProverQA self-distillation collator: SUBCLASSES the OPSD repo's SelfDistillationDataCollator
so the output-field schema (student_prompts / student_prompt_lengths_per_example / teacher_prompts
/ ...) is IDENTICAL to what OPSDTrainer expects. We only override the per-example PROMPT STRINGS
to use our NL->FOL student / privileged-teacher prompts.

The dataset rows carry: ctx, q, gold_fol_premises, gold_fol_conclusion. We monkey-patch the
prompt construction by overriding __call__ but delegating tokenization to the parent via a shim:
we map our content onto the parent's `problem`/`solution` fields with OUR templates pre-built.
"""
import torch
from data_collator import SelfDistillationDataCollator

SYSTEM_NOTE = (
    "You translate a natural-language logical-reasoning problem into first-order logic (FOL). "
    "Output ONE ```fol``` block: one formula per premise, then a final line `⊢ conclusion`. "
    "Use ∀ ∃ ∧ ∨ ¬ → ↔ ⊕, predicates like likes(Alice, Bob). Do NOT decide truth; just translate."
)


import os as _os
_OPSD_STYLE = _os.environ.get("OPSD_PROMPT_STYLE") == "opsd"
if _OPSD_STYLE:
    import sys as _sys
    _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
    import prompts_opsd_style as _PS

_KK = _os.environ.get("KK_TASK") == "1"
if _KK:
    import sys as _sys2
    _sys2.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    import kk_task as _KKM

_DQA = _os.environ.get("DIRECTQA") == "1"
if _DQA:
    import sys as _sys3
    _sys3.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    import directqa as _DQM

def _student_text(ctx, q):
    if _KK:
        return _KKM.student_text(ctx)          # KK student/base view = the puzzle verbatim
    if _DQA:
        return _DQM.student_text(ctx, q)        # direct-QA base/student view (premises+statement; verdict task)
    if _OPSD_STYLE:
        return _PS.user_base(ctx, q)
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def _teacher_text_tier3(ctx, q, gold_prem, gold_concl, gold_answer=None):
    """TIER 3 teacher context. ProverQA: gold FOL translation. KK: puzzle + solution to rationalize."""
    if _KK:
        return _KKM.gold_text(ctx, gold_answer)   # gold priv = show the good/bad assignment, rationalize it
    if _DQA:
        return _DQM.gold_text(ctx, gold_answer, q)  # direct-QA gold = teacher shown the correct verdict, rationalize
    if _OPSD_STYLE:
        return _PS.user_priv_gold(ctx, q, gold_prem, gold_concl)
    gold = "\n".join(gold_prem) + f"\n⊢ {gold_concl}"
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            f"(For your private verification only — a known-correct FOL formalization is:\n"
            f"```fol\n{gold}\n```\n)\n\n"
            "Now FORMALIZE the problem yourself, reasoning as a genuine derivation FROM THE NATURAL "
            "LANGUAGE — identify entities, predicates, quantifiers, connectives — as if you had NOT "
            "been shown the answer. Your reasoning must NOT mention 'the reference'/'the answer'/that "
            "you were shown anything. Then output the final ```fol``` block.")


def _skeletonize(gold_prem, gold_concl):
    """Level-A STRUCTURE SKELETON of the gold FOL: rename predicate names -> P1,P2,... (consistent
    per-problem, by first appearance), KEEP everything else (connectives, quantifiers, grouping,
    polarity, variables, and REAL entity names). Strips ONLY which-English-word-maps-to-which-predicate;
    preserves the full logical structure + entity binding. Predicates are unary in ProverQA."""
    import re
    pid = {}
    # A predicate = an identifier immediately followed by '(' that is NOT a bound quantifier var.
    # Predicate names are multi-char snake_case but MAY embed capitals (e.g. specialized_in_Commelinidae);
    # match any identifier of length>=3 before '(' (entities like Alisson appear INSIDE parens, not before).
    PRED = re.compile(r'\b([A-Za-z][A-Za-z0-9_]{2,})\s*\(')
    def rename(f):
        for name in PRED.findall(f):
            if name not in pid:
                pid[name] = f"P{len(pid)+1}"
        out = f
        for name, sym in sorted(pid.items(), key=lambda kv: -len(kv[0])):  # longest-first, avoid prefix clobber
            out = re.sub(r'\b' + re.escape(name) + r'\s*\(', sym + '(', out)
        return out
    prem = [rename(p) for p in gold_prem]
    concl = rename(gold_concl)
    return "\n".join(prem) + f"\n⊢ {concl}"


def _skeletonize_partial(gold_prem, gold_concl, hide_frac):
    """PARTIAL skeleton: hide a random `hide_frac` of the DISTINCT predicate names (rename those -> P1,P2,...)
    and KEEP the real names for the rest — an interpolation between gold (hide_frac=0) and skeleton
    (hide_frac=1.0). The hidden SET is DETERMINISTIC per problem (seeded by content sum, no RNG → same
    hidden set across the 3 training epochs, resume-safe). Predicate list ordered by first appearance;
    we hide a content-seeded subset of that many names."""
    import re
    PRED = re.compile(r'\b([A-Za-z][A-Za-z0-9_]{2,})\s*\(')
    names = []
    for f in list(gold_prem) + [gold_concl]:
        for n in PRED.findall(f):
            if n not in names:
                names.append(n)
    nhide = int(round(hide_frac * len(names)))
    # deterministic pseudo-random subset: order names by a content-seeded hash, take the first nhide
    seed = sum(ord(c) for c in "".join(gold_prem) + gold_concl)
    order = sorted(range(len(names)), key=lambda i: ((seed * 2654435761 + i * 40503) % 1000003))
    hidden = set(names[i] for i in order[:nhide])
    pid = {}
    def rename(f):
        # assign P# ids only to HIDDEN names (by first appearance); keep revealed names verbatim
        for name in PRED.findall(f):
            if name in hidden and name not in pid:
                pid[name] = f"P{len(pid)+1}"
        out = f
        for name, sym in sorted(pid.items(), key=lambda kv: -len(kv[0])):
            out = re.sub(r'\b' + re.escape(name) + r'\s*\(', sym + '(', out)
        return out
    prem = [rename(p) for p in gold_prem]
    concl = rename(gold_concl)
    return "\n".join(prem) + f"\n⊢ {concl}", len(hidden), len(names)


def _teacher_text_skeleton_partial(ctx, q, gold_prem, gold_concl, hide_frac):
    """PARTIAL-SKELETON (skeleton+) teacher context: gold FOL with a random hide_frac of predicate names
    replaced by P1,P2,... (rest kept real). Interpolates gold↔skeleton. Tests whether PARTIAL grounding
    (reveal some names, force the teacher to derive the rest) beats FULL gold."""
    skel, nhid, ntot = _skeletonize_partial(gold_prem, gold_concl, hide_frac)
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            f"(For your private guidance only — a known-correct formalization, with SOME predicate names "
            f"hidden as P1, P2, ... (recover those from the natural language; the shown names are given):\n"
            f"```fol\n{skel}\n```\n)\n\n"
            "Now FORMALIZE the problem yourself, reasoning as a genuine derivation FROM THE NATURAL "
            "LANGUAGE — identify entities, predicates, quantifiers, connectives. Recover the hidden "
            "predicates from the NL. Your reasoning must NOT mention 'the hint'/'the reference'/that you "
            "were shown anything. Then output the final ```fol``` block.")


def _teacher_text_skeleton(ctx, q, gold_prem, gold_concl):
    """SKELETON-HINTED teacher context: a STRUCTURE skeleton of the gold FOL (predicate names hidden as
    P1,P2,...; operators/quantifiers/grouping/entities kept). Weaker privilege than Tier-3 (gold FOL):
    conveys the logical FORM but NOT the predicate grounding — the student must still map English -> predicates."""
    if _OPSD_STYLE:
        return _PS.user_priv_skeleton(ctx, q, gold_prem, gold_concl)
    skel = _skeletonize(gold_prem, gold_concl)
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            f"(For your private guidance only — the correct formalization has THIS LOGICAL STRUCTURE, "
            f"with the actual predicate names hidden as P1, P2, ... (you must recover them from the "
            f"natural language):\n```fol\n{skel}\n```\n)\n\n"
            "Now FORMALIZE the problem yourself, reasoning as a genuine derivation FROM THE NATURAL "
            "LANGUAGE — identify entities, predicates, quantifiers, connectives. Use the structure as "
            "a hint but recover the real predicates. Your reasoning must NOT mention 'the hint'/'the "
            "structure'/that you were shown anything. Then output the final ```fol``` block.")


def _ungroup(skel_text):
    """R2 transform: strip GROUPING parens from a skeleton, KEEP predicate-argument parens. A '(' is
    a predicate-arg paren iff immediately preceded by an identifier char (e.g. 'P1(' or 'x('); otherwise
    it's a grouping paren. Walk chars with a stack tagging each '(' arg|grp; drop the grp pair. Result:
    same operator tokens + order + names-hidden, but operator SCOPING/precedence removed (e.g.
    'P1(x) → (P2(x) ∧ P3(x))' -> 'P1(x) → P2(x) ∧ P3(x)', now ambiguous whether ∧ is in the consequent)."""
    import re
    out, stack = [], []
    for i, ch in enumerate(skel_text):
        if ch == '(':
            prev = skel_text[i-1] if i > 0 else ' '
            kind = 'arg' if re.match(r'[A-Za-z0-9_]', prev) else 'grp'
            stack.append(kind)
            if kind == 'arg':
                out.append(ch)
        elif ch == ')':
            kind = stack.pop() if stack else 'arg'
            if kind == 'arg':
                out.append(ch)
        else:
            out.append(ch)
    return ''.join(out)


def _teacher_text_ungrouped(ctx, q, gold_prem, gold_concl):
    """R2 UNGROUPED-SKELETON teacher context: the skeleton with GROUPING parens removed — same operators,
    quantifiers, polarity, names-hidden, but the OPERATOR SCOPE/NESTING stripped (the student must
    reconstruct precedence). One rung THINNER than skeleton; isolates 'is figuring out the nesting the
    hard part, or just knowing which operators are present?'. ~93% of ProverQA problems differ from skeleton."""
    skel = _skeletonize(gold_prem, gold_concl)
    ung = _ungroup(skel)
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            f"(For your private guidance only — the correct formalization uses THESE OPERATORS in roughly "
            f"this arrangement, with predicate names hidden as P1, P2, ... AND the parenthesization removed "
            f"(you must work out how the operators GROUP/nest, and recover the predicates from the natural "
            f"language):\n```fol\n{ung}\n```\n)\n\n"
            "Now FORMALIZE the problem yourself, reasoning as a genuine derivation FROM THE NATURAL "
            "LANGUAGE — identify entities, predicates, quantifiers, connectives, and how they nest. Use "
            "the operators as a hint but work out the correct grouping and recover the real predicates. "
            "Your reasoning must NOT mention 'the hint'/'the structure'/that you were shown anything. "
            "Then output the final ```fol``` block.")


def _vocab(gold_prem, gold_concl):
    """The unordered PREDICATE VOCABULARY of the gold FOL: the SET of predicate names used, with
    NO structure/binding. The COMPLEMENT of the skeleton hint — skeleton hands over structure and
    hides names; vocab hands over names (grounding) and hides structure. Tests: is naming/grounding
    the bottleneck of autoformalization, or is recovering the logical FORM?  Sorted alphabetically
    so first-appearance order leaks nothing about which predicate is the conclusion's."""
    import re
    PRED = re.compile(r'\b([A-Za-z][A-Za-z0-9_]{2,})\s*\(')
    names = set()
    for f in list(gold_prem) + [gold_concl]:
        names.update(PRED.findall(f))
    return ", ".join(sorted(names))


def _teacher_text_mapping(ctx, q, gold_prem, gold_concl):
    """MAPPING teacher context: the gold FOL aligned PER NL SENTENCE (sentence i -> premise formula i),
    plus question -> conclusion. Same information as Tier-3 gold, but presented compositionally so the
    sentence->formula correspondence is explicit — targets gold's residual STRUCTURE errors. From gold only."""
    if _OPSD_STYLE:
        return _PS.user_priv_mapping(ctx, q, gold_prem, gold_concl)
    import re as _re
    sents=[s for s in _re.split(r'(?<=[.])\s+', ctx.strip()) if s.strip()]
    lines=[]
    for i,(s,f) in enumerate(zip(sents, gold_prem), 1):
        lines.append(f'  Statement {i}: "{s}"  ->  {f}')
    for f in gold_prem[len(sents):]:
        lines.append(f'  (additional premise)  ->  {f}')
    mapping="\n".join(lines)
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            f"(For your private guidance only — here is the gold FOL for EACH statement and the question, "
            f"so you can see how each sentence maps to its formula:\n{mapping}\n"
            f'  Question: "{q}"  ->  ⊢ {gold_concl}\n)\n\n'
            "Now FORMALIZE the problem yourself, reasoning as a genuine derivation FROM THE NATURAL "
            "LANGUAGE — identify entities, predicates, quantifiers, connectives — as if you had NOT been "
            "shown the mapping. Your reasoning must NOT mention 'the mapping'/'the hint'/that you were shown "
            "anything. Then output the final ```fol``` block.")

def _teacher_text_vocab(ctx, q, gold_prem, gold_concl):
    """VOCAB-HINTED teacher context: the gold FOL's predicate SET only (no structure). Weaker than
    Tier-3; complement of skeleton. Hands over WHICH predicates exist; student recovers the form."""
    vocab = _vocab(gold_prem, gold_concl)
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            f"(For your private guidance only — the correct formalization uses EXACTLY these predicates "
            f"(unordered; you must work out how they connect, their quantifiers, and over which entities):\n"
            f"PREDICATES: {vocab}\n)\n\n"
            "Now FORMALIZE the problem yourself, reasoning as a genuine derivation FROM THE NATURAL "
            "LANGUAGE — work out the structure, quantifiers, connectives, and entity bindings. Use the "
            "predicate list as a hint but build the logical form yourself. Your reasoning must NOT mention "
            "'the hint'/'the predicates'/that you were shown anything. Then output the final ```fol``` block.")


def _teacher_text_gold_vocab(ctx, q, gold_prem, gold_concl):
    """GOLD + VOCAB reinforcement teacher context: the full Tier-3 gold FOL (complete grounding + structure),
    REINFORCED by restating the exact unordered predicate SET (the _vocab hint) prominently below the gold
    block. Same information as Tier-3 gold plus a salient, deduplicated, alphabetized list of exactly which
    predicate names the correct formalization uses — targets gold's residual predicate-coreference-split
    (the OPD-differential bug) by making the canonical predicate names unmissable. From gold_fol_* per row."""
    gold = "\n".join(gold_prem) + f"\n⊢ {gold_concl}"
    vocab = _vocab(gold_prem, gold_concl)
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            f"(For your private verification only — a known-correct FOL formalization is:\n"
            f"```fol\n{gold}\n```\n"
            f"It uses EXACTLY these predicates (unordered):\n"
            f"PREDICATES: {vocab}\n)\n\n"
            "Now FORMALIZE the problem yourself, reasoning as a genuine derivation FROM THE NATURAL "
            "LANGUAGE — identify entities, predicates, quantifiers, connectives — as if you had NOT "
            "been shown the answer. Your reasoning must NOT mention 'the reference'/'the answer'/'the "
            "predicates'/that you were shown anything. Then output the final ```fol``` block.")


def _teacher_text_gold_vocab_xor(ctx, q, gold_prem, gold_concl):
    """GOLD + VOCAB + XOR-clarification teacher context: _teacher_text_gold_vocab plus an explicit
    directive to render an exclusive-or relationship as ⊕ — targets BOTH gold's residual predicate-
    coreference-split (via the vocab reinforcement) AND the high-volume dropped-⊕ / XOR-as-∨ failure
    (via the XOR directive). The XOR sentence is stated verbatim as requested."""
    gold = "\n".join(gold_prem) + f"\n⊢ {gold_concl}"
    vocab = _vocab(gold_prem, gold_concl)
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            f"(For your private verification only — a known-correct FOL formalization is:\n"
            f"```fol\n{gold}\n```\n"
            f"It uses EXACTLY these predicates (unordered):\n"
            f"PREDICATES: {vocab}\n)\n\n"
            "You should translate XOR relationship into ⊕.\n\n"
            "Now FORMALIZE the problem yourself, reasoning as a genuine derivation FROM THE NATURAL "
            "LANGUAGE — identify entities, predicates, quantifiers, connectives — as if you had NOT "
            "been shown the answer. Your reasoning must NOT mention 'the reference'/'the answer'/'the "
            "predicates'/that you were shown anything. Then output the final ```fol``` block.")


def _teacher_text_gold_xor(ctx, q, gold_prem, gold_concl):
    """GOLD + XOR-clarification teacher SCORING context: the Tier-3 gold FOL (inline SYSTEM_NOTE
    construction, identical to _teacher_text_tier3's non-OPSD branch) plus the verbatim XOR directive,
    WITHOUT the vocab reinforcement. Isolates the dropped-⊕ / XOR-as-∨ fix from the vocab block (which
    per the ProverQA table worsens coreference-split). Verified byte-identical to _teacher_text_tier3
    plus the single XOR line; pairs with gen.user_priv_gold_xor so a gold_xor SFT cell differs from the
    gold SFT baseline ONLY by this line. XOR sentence reused verbatim from _teacher_text_gold_vocab_xor."""
    gold = "\n".join(gold_prem) + f"\n⊢ {gold_concl}"
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            f"(For your private verification only — a known-correct FOL formalization is:\n"
            f"```fol\n{gold}\n```\n)\n\n"
            "You should translate XOR relationship into ⊕.\n\n"
            "Now FORMALIZE the problem yourself, reasoning as a genuine derivation FROM THE NATURAL "
            "LANGUAGE — identify entities, predicates, quantifiers, connectives — as if you had NOT "
            "been shown the answer. Your reasoning must NOT mention 'the reference'/'the answer'/that "
            "you were shown anything. Then output the final ```fol``` block.")


def _teacher_text_gold_coref(ctx, q, gold_prem, gold_concl):
    """GOLD + coref-consistency teacher SCORING context: _teacher_text_gold_xor with the consistent-naming
    directive instead of the XOR line. Pairs with gen.user_priv_gold_coref so a gold_coref cell differs
    from the gold baseline ONLY by this one line. Tests if the coref hint offsets gold-induced coref-split."""
    gold = "\n".join(gold_prem) + f"\n⊢ {gold_concl}"
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            f"(For your private verification only — a known-correct FOL formalization is:\n"
            f"```fol\n{gold}\n```\n)\n\n"
            "Use one fixed predicate name per concept for the entire problem; once you name a property "
            "or relation, reuse that exact spelling everywhere — never introduce a spelling or "
            "morphological variant of a predicate you already used.\n\n"
            "Now FORMALIZE the problem yourself, reasoning as a genuine derivation FROM THE NATURAL "
            "LANGUAGE — identify entities, predicates, quantifiers, connectives — as if you had NOT "
            "been shown the answer. Your reasoning must NOT mention 'the reference'/'the answer'/that "
            "you were shown anything. Then output the final ```fol``` block.")


def _teacher_text_base_xor(ctx, q):
    """BASE + XOR-clarification teacher SCORING context: the plain no-privilege student view (bare NL
    formalization prompt, identical to _student_text's FOL branch) plus the verbatim XOR directive and
    NOTHING else — no gold FOL, no vocab. Differs from the base (opd) teacher text (t = _student_text)
    by ONLY this one line, so a base_xor cell isolates the XOR-translation rule as the sole privilege.
    Pairs with gen.user_base_xor so the SFT trace prompt and the scoring context match."""
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            "You should translate XOR relationship into ⊕.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def _teacher_text_base_fadrop(ctx, q):
    """BASE + ∀-retention teacher SCORING context: plain no-privilege student view plus the single
    universal-quantifier directive; byte-identical to gen.user_base_fadrop plus the SYSTEM_NOTE every
    teacher context carries. Differs from the base (opd) teacher text (t = _student_text) by ONLY this line."""
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            "Formalize every general rule (a statement about all, every, any, or each individual) with "
            "an explicit universal quantifier over a variable, e.g. ∀x (P(x) → Q(x)); never ground a "
            "general rule to one specific named individual.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def _teacher_text_base_verify(ctx, q):
    """BASE + self-verification/repair teacher SCORING context; byte-identical to gen.user_base_verify
    plus the SYSTEM_NOTE. Differs from the base (opd) teacher text (t = _student_text) by ONLY this line."""
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            "After drafting the formalization, examine it: verify that the premise formulas actually "
            "entail a definite verdict (True or False) on the statement. If the statement is not "
            "derivable, find the premise you dropped or mis-translated and correct it so the derivation "
            "resolves — do not settle for an undecided answer.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def _teacher_text_base_fadrop_think(ctx, q):
    """BASE + ∀-retention THINK-ALOUD teacher SCORING context; byte-identical to
    gen.user_base_fadrop_think plus the SYSTEM_NOTE."""
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            "As you translate, for each general statement (about all, every, each, or any individual) add "
            "ONE short parenthetical noting it is universal, e.g. \"(universal rule: ∀x (A(x) → B(x)))\", "
            "then move on — keep the rest of your reasoning brief and focused on the derivation.\n\n"
            "You MUST finish with the complete formalization as a single ```fol code block: every premise "
            "formula, then `⊢ conclusion`.")


def _teacher_text_base_symcopy(ctx, q):
    """autonomous search: verbatim predicate-symbol copying teacher context; pairs with gen.user_base_symcopy."""
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            "Treat every capitalized predicate as a fixed symbol and copy it exactly each time it appears "
            "— never pluralize it or change its spelling (write Sterpus(x) everywhere, never Sterpuses(x)); "
            "give the statement the exact predicate symbol the premises use.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def _teacher_text_base_chain(ctx, q):
    """autonomous search: ∀-retention + verbatim copying teacher context; pairs with gen.user_base_chain."""
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            "Keep an explicit universal quantifier on every general rule, e.g. ∀x (X(x) → Y(x)); and copy "
            "each predicate symbol exactly wherever it recurs — never pluralize or alter it — so the rules "
            "chain to the conclusion.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def _teacher_text_base_combo(ctx, q):
    """autonomous search wave2: curated non-backfiring stack teacher context; pairs with gen.user_base_combo."""
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            "Follow all three rules: (1) keep an explicit universal quantifier on every general rule, "
            "∀x (X(x) → Y(x)); (2) copy each predicate symbol exactly wherever it recurs — never pluralize "
            "or alter it; (3) output only well-formed FOL — balanced parentheses, atoms as name(args), no prose.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def _teacher_text_base_derive(ctx, q):
    """autonomous search wave2: connectivity/chaining teacher context; pairs with gen.user_base_derive."""
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            "Make the conclusion derivable: every predicate used in the conclusion must connect through the "
            "premise rules back to the stated facts about the named individual, so keep predicate names "
            "identical across premises and conclusion and retain each rule's quantifier, so every link chains.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def _teacher_text_base_complete_ground(ctx, q):
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            "Formalize every premise (skip or merge nothing); in particular write each stated fact about a "
            "named individual as a ground atom, e.g. Dumpus(polly), and never omit these base facts. Then give the conclusion.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")
def _teacher_text_base_complete_neg(ctx, q):
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            "Formalize every premise (skip or merge nothing), preserving every negation exactly — translate "
            "'not' or 'no' as ¬. Then give the conclusion.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")
def _teacher_text_base_complete_nohalluc(ctx, q):
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            "Formalize every premise (skip or merge nothing), using only predicates and names that appear in "
            "the premises — never introduce a predicate that is not stated. Then give the conclusion.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")
def _teacher_text_base_goldshape(ctx, q):
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            "Use this exact shape: write each general rule as ∀x (P(x) → Q(x)) on its own line, each stated "
            "fact as a ground atom name(args), one formula per premise, then `⊢ conclusion`.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")
def _teacher_text_base_complete_concise(ctx, q):
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            "Formalize every premise (skip or merge nothing). Keep your reasoning brief and produce the FOL "
            "block promptly rather than deliberating at length. Then give the conclusion.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")
def _teacher_text_base_groundfacts(ctx, q):
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            "List every stated fact about each named individual as a ground atom, e.g. Dumpus(polly), and "
            "never omit one; then the rules and the conclusion.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def _teacher_text_base_onepremise(ctx, q):
    """wave4 teacher context: strict 1:1 premise->formula mapping; pairs with gen.user_base_onepremise."""
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            "Write exactly one FOL formula for each premise, in the order given — a strict one-to-one "
            "mapping — then `⊢ conclusion`. Never drop, merge, split, reorder, or invent a premise.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def _teacher_text_base_complete_derive(ctx, q):
    """wave4 teacher context: completeness + connectivity; pairs with gen.user_base_complete_derive."""
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            "Formalize every premise as its own formula (skip or merge nothing), and ensure the conclusion's "
            "predicate connects back through the rules to the named individual's facts — keep predicate names "
            "identical across premises and conclusion so the chain links.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def _teacher_text_base_maxfmt(ctx, q):
    """wave4 teacher context: kitchen sink; pairs with gen.user_base_maxfmt."""
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            "Formalize every premise as its own formula (skip/merge nothing); keep an explicit ∀ on every "
            "general rule; fully parenthesize so precedence is explicit; use each predicate name exactly and "
            "consistently (never a spelling/plural variant); and output only well-formed FOL. Then give the conclusion.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def _teacher_text_base_complete_fa(ctx, q):
    """wave3 teacher context: completeness + ∀-retention; pairs with gen.user_base_complete_fa."""
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            "Formalize every premise as its own separate formula — do not skip, merge, or paraphrase any "
            "premise — and write every general rule with an explicit universal quantifier, ∀x (X(x) → Y(x)). "
            "Then give the conclusion.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def _teacher_text_base_complete_all(ctx, q):
    """wave3 teacher context: completeness + safe formatting; pairs with gen.user_base_complete_all."""
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            "Formalize every premise as its own separate formula (do not skip, merge, or paraphrase any); "
            "write every general rule with an explicit ∀x (X(x) → Y(x)); fully parenthesize so precedence is "
            "explicit; and output only well-formed FOL — balanced parentheses, atoms as name(args), no prose. "
            "Then give the conclusion.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def _teacher_text_base_faithful(ctx, q):
    """wave3 teacher context: high-level completeness+fidelity; pairs with gen.user_base_faithful."""
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            "Produce a complete and faithful FOL translation: include a formula for every premise and the "
            "statement, preserve each predicate name and quantifier exactly as stated, and make sure the "
            "statement is decidable from the premises.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def _teacher_text_base_complete(ctx, q):
    """autonomous search: premise-completeness teacher context; pairs with gen.user_base_complete."""
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            "Formalize every premise as its own separate formula and include all of them — do not skip, "
            "merge, or paraphrase any premise; then give the conclusion.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def _teacher_text_base_fascope(ctx, q):
    """BASE + precedence-parenthesization teacher SCORING context; pairs with gen.user_base_fascope."""
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            "Fully parenthesize so operator precedence is explicit: never leave ∧, ∨, or ⊕ ungrouped "
            "next to →; write (A(x) ∧ B(x)) → C(x), not A(x) ∧ B(x) → C(x).\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def _teacher_text_base_coref(ctx, q):
    """BASE + consistent-naming teacher SCORING context; pairs with gen.user_base_coref."""
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            "Use one fixed predicate name per concept for the entire problem; once you name a property "
            "or relation, reuse that exact spelling everywhere — never introduce a spelling or "
            "morphological variant of a predicate you already used.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def _teacher_text_base_verbatim(ctx, q):
    """BASE + verbatim-transcription teacher SCORING context; pairs with gen.user_base_verbatim."""
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            "Copy every predicate and entity name verbatim from the premises — character for character, "
            "exact spelling — and reuse that identical spelling everywhere it appears, including the "
            "conclusion; these names are arbitrary nonce-words, so never regularize, abbreviate, "
            "pluralize, or otherwise alter a name.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def _teacher_text_base_syntax(ctx, q):
    """BASE + valid-syntax teacher SCORING context; pairs with gen.user_base_syntax."""
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            "Output only well-formed first-order logic: balanced parentheses, every atom written as "
            "name(args), and no English words, set notation, or undefined symbols inside a formula.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def _teacher_text_base_xor_syntax(ctx, q):
    """BASE + BOTH XOR-clarification and valid-syntax teacher SCORING context; the two directive lines
    are byte-identical to _teacher_text_base_xor and _teacher_text_base_syntax. Pairs with
    gen.user_base_xor_syntax so the SFT trace prompt and the OPD scoring context match."""
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            "You should translate XOR relationship into ⊕.\n\n"
            "Output only well-formed first-order logic: balanced parentheses, every atom written as "
            "name(args), and no English words, set notation, or undefined symbols inside a formula.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def _teacher_text_base_all5(ctx, q):
    """BASE + ALL FIVE instruction directives stacked (Unpars + XOR + ∀-drop + ∀-scope + Coref) teacher
    SCORING context; each directive line is byte-identical to its single-hint _teacher_text_* function.
    Pairs with gen.user_base_all5 so the SFT trace prompt and the scoring context match."""
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            "Output only well-formed first-order logic: balanced parentheses, every atom written as "
            "name(args), and no English words, set notation, or undefined symbols inside a formula.\n\n"
            "You should translate XOR relationship into ⊕.\n\n"
            "Formalize every general rule (a statement about all, every, any, or each individual) with "
            "an explicit universal quantifier over a variable, e.g. ∀x (P(x) → Q(x)); never ground a "
            "general rule to one specific named individual.\n\n"
            "Fully parenthesize so operator precedence is explicit: never leave ∧, ∨, or ⊕ ungrouped "
            "next to →; write (A(x) ∧ B(x)) → C(x), not A(x) ∧ B(x) → C(x).\n\n"
            "Use one fixed predicate name per concept for the entire problem; once you name a property "
            "or relation, reuse that exact spelling everywhere — never introduce a spelling or "
            "morphological variant of a predicate you already used.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def _perturb_fol(gold_prem, gold_concl):
    """Make ONE PLAUSIBLE-WRONG FOL from the gold: apply a single meaning-changing but syntactically
    valid edit (swap a connective →/∧/∨/⊕/↔ or a quantifier ∀/∃; fall back to flipping conclusion
    polarity). Deterministic per-problem (seeded by content sum — no RNG, resume-safe). Produces a
    formula that LOOKS valid but is logically incorrect — the 'error boundary' for the contrastive hint."""
    prem = list(gold_prem)
    concl = gold_concl
    seed = sum(ord(c) for c in "".join(prem) + concl)
    CANDS = [("→", "∧"), ("∧", "∨"), ("∨", "∧"), ("⊕", "∨"), ("↔", "→"), ("∀", "∃")]
    order = CANDS[seed % len(CANDS):] + CANDS[:seed % len(CANDS)]
    block = prem + [concl]
    changed = False
    for a, b in order:
        for i, ln in enumerate(block):
            if a in ln:
                block[i] = ln.replace(a, b, 1); changed = True; break
        if changed:
            break
    if not changed:                                   # no swappable operator -> flip conclusion polarity
        c = block[-1]
        block[-1] = c.lstrip()[1:].lstrip() if c.lstrip().startswith("¬") else f"¬({c})"
    return "\n".join(block[:-1]) + f"\n⊢ {block[-1]}"


def _teacher_text_contrastive(ctx, q, gold_prem, gold_concl):
    """CONTRASTIVE teacher context (Apple 2605.10889 'Unmasking OPD' — contrastive priv best on HARD
    tasks): show the gold FOL AND a plausible-wrong FOL, asking the teacher to study the error boundary.
    Strictly more info than Tier-3 (gold + a negative) — the high-upside 'might beat gold' rung."""
    gold = "\n".join(gold_prem) + f"\n⊢ {gold_concl}"
    wrong = _perturb_fol(gold_prem, gold_concl)
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            f"(For your private guidance only — here is a known-correct formalization, AND a plausible "
            f"but INCORRECT one that makes a subtle logical error; study the difference so you avoid it:\n"
            f"CORRECT:\n```fol\n{gold}\n```\n"
            f"INCORRECT (do NOT reproduce — it gets the logic wrong):\n```fol\n{wrong}\n```\n)\n\n"
            "Now FORMALIZE the problem yourself, reasoning as a genuine derivation FROM THE NATURAL "
            "LANGUAGE — identify entities, predicates, quantifiers, connectives — as if you had NOT been "
            "shown anything. Your reasoning must NOT mention 'the reference'/'the correct/incorrect "
            "version'/that you were shown anything. Then output the final ```fol``` block.")


def _teacher_text_canonical(ctx, q, gold_prem, gold_concl):
    """CANONICAL-GOLD teacher context: the SAME gold FOL (full grounding, all predicate names shown), but
    rendered in ONE standardized surface form — commutative operands sorted, associativity flattened,
    premises sorted (entities + variable `x` untouched; semantics z3-verified identical to gold). Removes
    the ~arbitrary syntactic over-specification gold uses (98% of golds differ from canonical), giving a
    consistent lower-entropy teacher target. Tests: does a BETTER-FORMED gold beat raw gold at 1.7B-14B?"""
    import os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "core"))
    from canonicalize_fol import canonical_gold_string
    canon = canonical_gold_string(gold_prem, gold_concl)
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            f"(For your private verification only — a known-correct FOL formalization is:\n"
            f"```fol\n{canon}\n```\n)\n\n"
            "Now FORMALIZE the problem yourself, reasoning as a genuine derivation FROM THE NATURAL "
            "LANGUAGE — identify entities, predicates, quantifiers, connectives — as if you had NOT "
            "been shown the answer. Your reasoning must NOT mention 'the reference'/'the answer'/that "
            "you were shown anything. Then output the final ```fol``` block.")


def _teacher_text_diagnostic(ctx, q, gold_prem, gold_concl, student_fol):
    """STATIC DIAGNOSTIC teacher context: teacher sees the gold FOL AND the (frozen base) STUDENT'S OWN
    prior attempt, and is told to teach the DIFFERENCE — i.e. an error-aware privilege that targets where
    the student went wrong, rather than a static gold reference blind to the student. `student_fol` = the
    base model's parsed FOL for this problem (premises+concl rendered). If absent/unparseable, falls back
    to plain tier-3 gold (no diff to teach)."""
    gold = "\n".join(gold_prem) + f"\n⊢ {gold_concl}"
    if not student_fol:
        return _teacher_text_tier3(ctx, q, gold_prem, gold_concl)
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            f"(For your private guidance only — the CORRECT formalization is:\n```fol\n{gold}\n```\n"
            f"and here is a STUDENT'S ATTEMPT at this problem, which may contain errors:\n"
            f"```fol\n{student_fol}\n```\n"
            f"Study WHERE the student's attempt differs from the correct one — the specific predicates, "
            f"connectives, quantifiers, polarity, or scoping it got wrong.)\n\n"
            "Now FORMALIZE the problem yourself, reasoning as a genuine derivation FROM THE NATURAL "
            "LANGUAGE — identify entities, predicates, quantifiers, connectives — and get right exactly "
            "the things the attempt got wrong. Your reasoning must NOT mention 'the student'/'the attempt'/"
            "'the reference'/that you were shown anything. Then output the final ```fol``` block.")


def _teacher_text_diagnostic_skel(ctx, q, gold_prem, gold_concl, student_fol):
    """STATIC DIAGNOSTIC-SKELETON: like _teacher_text_diagnostic but at the STRUCTURE level — teacher sees
    the gold SKELETON and the student's-attempt SKELETON (both names->P1,P2,...; via _skeletonize), and
    teaches the structural difference (scoping/connective/quantifier errors), WITHOUT handing over gold
    predicate grounding. The skeleton-rung analogue of the diagnostic hint. Falls back to plain skeleton
    if the student attempt is absent/unparseable."""
    gold_skel = _skeletonize(gold_prem, gold_concl)
    if not student_fol:
        return _teacher_text_skeleton(ctx, q, gold_prem, gold_concl)
    # skeletonize the student's attempt independently (its own predicate->P# map; structure is what matters)
    stud_skel = _skeletonize(student_fol if isinstance(student_fol, list) else student_fol.split("\n"),
                             "")  # _skeletonize expects (premises_list, concl); pass whole block as premises, empty concl
    stud_skel = stud_skel.rstrip("\n⊢ ").rstrip()  # drop the empty trailing conclusion marker
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            f"(For your private guidance only — the correct formalization has THIS LOGICAL STRUCTURE "
            f"(predicate names hidden as P1,P2,...):\n```fol\n{gold_skel}\n```\n"
            f"and a STUDENT'S ATTEMPT had THIS structure (its own P-labels; may be wrong):\n"
            f"```fol\n{stud_skel}\n```\n"
            f"Study WHERE the student's structure differs — wrong connectives, quantifiers, polarity, or "
            f"how the operators nest/group — and recover the real predicates from the natural language.)\n\n"
            "Now FORMALIZE the problem yourself, reasoning FROM THE NATURAL LANGUAGE — work out the correct "
            "structure (getting right what the attempt got wrong) and recover the real predicates. Your "
            "reasoning must NOT mention 'the student'/'the structure'/that you were shown anything. Then "
            "output the final ```fol``` block.")


def _teacher_text_trace(ctx, q, trace, solver=False):
    """TIER 1/2 teacher context: a full reasoning trace in a Reference-Solution block, then re-derive.
    tier 2 (solver=False): frontier reasoning trace. tier 1 (solver=True): a SOLVER-VERIFIED derivation."""
    if _KK:
        # KK ladder/DPS: student sees the puzzle + an author's reasoning trace, re-derives its own answer.
        return (_KKM.student_text(ctx) +
                f"\n\nHere is reference reasoning from another solver:\n{trace}\n\n"
                "Using it as a hint, work out the answer with your OWN step-by-step reasoning, then end "
                "with the final answer in the exact format requested above. Do NOT mention the reference.")
    if solver:
        return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
                f"Here is a SOLVER-VERIFIED derivation for this problem — it formalizes, checks the FOL "
                f"with an automated solver, and repairs any error the solver reports:\n"
                f"=== Reference Solution Begin ===\n{trace}\n=== Reference Solution End ===\n\n"
                "Now FORMALIZE the problem yourself the same way: reason step by step from the natural "
                "language, mentally verify your FOL is solver-consistent, and output the final corrected "
                "```fol``` block.")
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            f"Here is a reference solution to this problem:\n"
            f"=== Reference Solution Begin ===\n{trace}\n=== Reference Solution End ===\n\n"
            "Now FORMALIZE the problem yourself, reasoning step by step from the natural language, "
            "then output the final ```fol``` block.")


def _teacher_text_trace_reinforced(ctx, q, trace, gold_prem, gold_concl):
    """LADDER + explicit gold REINFORCEMENT: the priv-student sees the gold FOL stated PROMINENTLY up front
    (tier-3 style, labeled known-correct) AND the size-matched reasoning trace that derives it. So gold is
    presented TWICE — once as a salient anchor at the top, once as the trace's endpoint. Tests whether
    explicitly re-stating gold (vs leaving it buried in the trace) helps the scorer use it as an anchor,
    or whether it washes out the reasoning benefit by pulling the distribution back toward pure tier-3."""
    gold = "\n".join(gold_prem) + f"\n⊢ {gold_concl}"
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            f"(For your private verification only — the known-correct FOL formalization is:\n"
            f"```fol\n{gold}\n```\n)\n\n"
            f"And here is a SOLVER-VERIFIED derivation showing how to reach it, reasoning from the natural "
            f"language:\n=== Reference Solution Begin ===\n{trace}\n=== Reference Solution End ===\n\n"
            "Now FORMALIZE the problem yourself: reason step by step from the natural language exactly as if "
            "you had NOT been shown the answer (do NOT mention the reference/answer), and output the final "
            "```fol``` block.")


def _chat_ids(tok, content, thinking):
    """Mistral-correct prompt tokenization: emit control tokens ([INST]/[SYSTEM_PROMPT]) as SPECIAL-TOKEN
    IDs. The tokenize=False -> string -> re-tokenize path mis-encodes them as LITERAL TEXT. Returns list[int]."""
    r = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                add_generation_prompt=True)
    if not isinstance(r, list):          # BatchEncoding / dict
        r = r["input_ids"]
    if r and isinstance(r[0], list):      # batched -> single row
        r = r[0]
    return list(r)


def _trunc_pad(id_lists, max_length, left, pad_id):
    """Right/left-truncate each pre-tokenized id list to max_length, then RIGHT-pad the batch to its max
    length (padding_side='right'). Mirrors tok(strings, padding='max_length', truncation=True,
    return_tensors='pt') for the Mistral token-id path. Returns (enc_dict, per_example_lens, batch_max)."""
    trunc = []
    for ids in id_lists:
        if len(ids) > max_length:
            ids = ids[-max_length:] if left else ids[:max_length]
        trunc.append(ids)
    lens = [len(x) for x in trunc]
    bmax = max(lens)
    input_ids = torch.full((len(trunc), bmax), pad_id, dtype=torch.long)
    attn = torch.zeros((len(trunc), bmax), dtype=torch.long)
    for i, ids in enumerate(trunc):
        input_ids[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        attn[i, :len(ids)] = 1
    return {"input_ids": input_ids, "attention_mask": attn}, lens, bmax


class ProverQACollator(SelfDistillationDataCollator):
    """Same output schema as the parent; FOL prompts. Maps our columns onto the parent by
    rewriting each feature to {'problem': <student NL>, 'solution': <gold FOL>} is NOT enough
    because the parent hardcodes 'Problem: ...' wrappers — so we instead re-implement __call__
    minimally by reusing the parent's tokenization helpers via super() on rewritten prompt lists.
    Simplest robust route: pre-render prompts here and call the parent's tokenizer path."""

    def __call__(self, features):
        # Build a synthetic feature list where 'problem'/'solution' already contain OUR full
        # prompt text, and neutralize the parent's wrappers by overriding the templates at runtime.
        # We bypass the parent's hardcoded wrappers by temporarily swapping its f-strings: easiest
        # is to fully re-render here and tokenize with the SAME logic as the parent.
        tok = self.tokenizer
        _mistral = "mistral" in type(tok).__name__.lower()   # mistral_common tokenizer -> token-id path
        tier = getattr(self, "tier", 3)
        # hint ∈ {None, "skeleton", "vocab", "contrastive"}: a privilege WEAKER (or contrastive) than
        # the Tier-3 gold FOL, on the gold-FOL dataset path. `skeleton=True` kept for back-compat.
        hint = getattr(self, "hint", None) or ("skeleton" if getattr(self, "skeleton", False) else None)
        student_prompts, teacher_prompts, comps = [], [], []
        for f in features:
            s = _student_text(f["ctx"], f["q"])
            if tier in (1, 2):
                # Tier 1/2: teacher conditions on a reasoning trace (solver-interactive / frontier),
                # carried in the row's 'frontier_trace' field, via the Reference-Solution block.
                # tier 1 => solver-verified framing (emulate verify->repair); tier 2 => plain reference.
                if getattr(self, "reinforce_gold", False):
                    # LADDER + explicit gold reinforcement: prominent gold block + the trace.
                    t = _teacher_text_trace_reinforced(f["ctx"], f["q"], f["frontier_trace"],
                                                        f["gold_fol_premises"], f["gold_fol_conclusion"])
                else:
                    t = _teacher_text_trace(f["ctx"], f["q"], f["frontier_trace"], solver=(tier == 1))
            elif hint == "skeleton":
                # SKELETON-HINTED: teacher sees the gold FOL's STRUCTURE (predicates -> P1,P2,...),
                # a weaker privilege than Tier-3 (gold FOL output). Derived from gold_fol_* per row.
                t = _teacher_text_skeleton(f["ctx"], f["q"], f["gold_fol_premises"], f["gold_fol_conclusion"])
            elif hint == "vocab":
                # VOCAB-HINTED: teacher sees the predicate SET only (complement of skeleton).
                t = _teacher_text_vocab(f["ctx"], f["q"], f["gold_fol_premises"], f["gold_fol_conclusion"])
            elif hint == "gold_vocab":
                # GOLD + VOCAB: full gold FOL, reinforced with the explicit predicate SET.
                t = _teacher_text_gold_vocab(f["ctx"], f["q"], f["gold_fol_premises"], f["gold_fol_conclusion"])
            elif hint == "gold_vocab_xor":
                # GOLD + VOCAB + XOR directive: gold+vocab plus "translate XOR relationship into ⊕".
                t = _teacher_text_gold_vocab_xor(f["ctx"], f["q"], f["gold_fol_premises"], f["gold_fol_conclusion"])
            elif hint == "gold_xor":
                # GOLD + XOR directive, NO vocab: pure Tier-3 gold plus "translate XOR relationship into ⊕".
                # Byte-identical to the gold (tier-3) scoring context plus the one XOR line.
                t = _teacher_text_gold_xor(f["ctx"], f["q"], f["gold_fol_premises"], f["gold_fol_conclusion"])
            elif hint == "gold_coref":
                t = _teacher_text_gold_coref(f["ctx"], f["q"], f["gold_fol_premises"], f["gold_fol_conclusion"])
            elif hint == "mapping":
                # MAPPING: gold FOL aligned per NL sentence (compositional gold); targets gold's structure errors.
                t = _teacher_text_mapping(f["ctx"], f["q"], f["gold_fol_premises"], f["gold_fol_conclusion"])
            elif hint == "contrastive":
                # CONTRASTIVE: teacher sees gold FOL + a plausible-wrong FOL (error boundary).
                t = _teacher_text_contrastive(f["ctx"], f["q"], f["gold_fol_premises"], f["gold_fol_conclusion"])
            elif hint == "ungrouped":
                # R2 UNGROUPED: skeleton minus grouping parens (operator scope removed).
                t = _teacher_text_ungrouped(f["ctx"], f["q"], f["gold_fol_premises"], f["gold_fol_conclusion"])
            elif hint == "base_xor":
                # BASE + XOR directive: no-privilege NL view + the single "translate XOR into ⊕" line.
                # Teacher's ONLY privilege is the XOR rule (no gold). Student rolls out on the plain
                # prompt s; the teacher scores under this XOR-hinted context.
                t = _teacher_text_base_xor(f["ctx"], f["q"])
            elif hint == "base_fadrop":
                t = _teacher_text_base_fadrop(f["ctx"], f["q"])
            elif hint == "base_fadrop_think":
                t = _teacher_text_base_fadrop_think(f["ctx"], f["q"])
            elif hint == "base_symcopy":
                t = _teacher_text_base_symcopy(f["ctx"], f["q"])
            elif hint == "base_chain":
                t = _teacher_text_base_chain(f["ctx"], f["q"])
            elif hint == "base_complete":
                t = _teacher_text_base_complete(f["ctx"], f["q"])
            elif hint == "base_combo":
                t = _teacher_text_base_combo(f["ctx"], f["q"])
            elif hint == "base_derive":
                t = _teacher_text_base_derive(f["ctx"], f["q"])
            elif hint == "base_complete_fa":
                t = _teacher_text_base_complete_fa(f["ctx"], f["q"])
            elif hint == "base_complete_all":
                t = _teacher_text_base_complete_all(f["ctx"], f["q"])
            elif hint == "base_faithful":
                t = _teacher_text_base_faithful(f["ctx"], f["q"])
            elif hint == "base_onepremise":
                t = _teacher_text_base_onepremise(f["ctx"], f["q"])
            elif hint == "base_complete_derive":
                t = _teacher_text_base_complete_derive(f["ctx"], f["q"])
            elif hint == "base_maxfmt":
                t = _teacher_text_base_maxfmt(f["ctx"], f["q"])
            elif hint == "base_complete_ground":
                t = _teacher_text_base_complete_ground(f["ctx"], f["q"])
            elif hint == "base_complete_neg":
                t = _teacher_text_base_complete_neg(f["ctx"], f["q"])
            elif hint == "base_complete_nohalluc":
                t = _teacher_text_base_complete_nohalluc(f["ctx"], f["q"])
            elif hint == "base_goldshape":
                t = _teacher_text_base_goldshape(f["ctx"], f["q"])
            elif hint == "base_complete_concise":
                t = _teacher_text_base_complete_concise(f["ctx"], f["q"])
            elif hint == "base_groundfacts":
                t = _teacher_text_base_groundfacts(f["ctx"], f["q"])
            elif hint == "base_verify":
                t = _teacher_text_base_verify(f["ctx"], f["q"])
            elif hint == "base_fascope":
                t = _teacher_text_base_fascope(f["ctx"], f["q"])
            elif hint == "base_coref":
                t = _teacher_text_base_coref(f["ctx"], f["q"])
            elif hint == "base_verbatim":
                t = _teacher_text_base_verbatim(f["ctx"], f["q"])
            elif hint == "base_syntax":
                t = _teacher_text_base_syntax(f["ctx"], f["q"])
            elif hint == "base_xor_syntax":
                t = _teacher_text_base_xor_syntax(f["ctx"], f["q"])
            elif hint == "base_all5":
                t = _teacher_text_base_all5(f["ctx"], f["q"])
            elif hint == "opd":
                # OPD: NO-PRIVILEGE teacher — teacher sees the SAME NL-only prompt as the student (a
                # separate served model provides the capacity advantage; there is no gold in-context).
                t = s
            elif hint == "partial":
                # SKELETON+ : hide a random hide_frac of predicate names (interpolate gold↔skeleton).
                hf = getattr(self, "hide_frac", 0.5)
                t = _teacher_text_skeleton_partial(f["ctx"], f["q"], f["gold_fol_premises"], f["gold_fol_conclusion"], hf)
            elif hint == "canonical":
                # CANONICAL-GOLD: full gold, standardized surface form (sorted operands/premises). z3-verified ≡ gold.
                t = _teacher_text_canonical(f["ctx"], f["q"], f["gold_fol_premises"], f["gold_fol_conclusion"])
            elif hint == "diagnostic":
                # STATIC DIAGNOSTIC: gold + the frozen-base student's own attempt -> teach the diff.
                t = _teacher_text_diagnostic(f["ctx"], f["q"], f["gold_fol_premises"], f["gold_fol_conclusion"],
                                             f.get("student_fol"))
            elif hint == "diagnostic_skel":
                # STATIC DIAGNOSTIC-SKELETON: gold-skel + student-attempt-skel -> teach structural diff.
                t = _teacher_text_diagnostic_skel(f["ctx"], f["q"], f["gold_fol_premises"], f["gold_fol_conclusion"],
                                                  f.get("student_fol"))
            else:
                t = _teacher_text_tier3(f["ctx"], f["q"], f["gold_fol_premises"], f["gold_fol_conclusion"],
                                        f.get("gold_answer"))
            if _mistral:
                student_prompts.append(_chat_ids(tok, s, self.student_thinking))
                teacher_prompts.append(_chat_ids(tok, t, self.teacher_thinking))
            else:
                student_prompts.append(tok.apply_chat_template(
                    [{"role": "user", "content": s}], tokenize=False, add_generation_prompt=True,
                    enable_thinking=self.student_thinking))
                teacher_prompts.append(tok.apply_chat_template(
                    [{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True,
                    enable_thinking=self.teacher_thinking))
            # OFF-POLICY-STATIC (soft-SFT control): instead of the student GENERATING the completion
            # on-policy, teacher-force BOTH student and teacher on the fixed privileged-Gold TRACE tokens
            # (row['full_text']) and run the SAME forward-KL. Isolates soft-KL-objective from on-policy-ness.
            if getattr(self, "off_policy_static", False):
                comps.append(f.get("full_text", "") or "")

        # Teacher prompt (tier 1/2) embeds a full reasoning trace -> needs a MUCH larger budget than
        # the student prompt, and must truncate from the LEFT so the TAIL (final corrected FOL) is kept.
        # Same rule as max_completion below: no silent fallback. The old `or (self.max_length * 4)`
        # silently gave the teacher 4x the STUDENT prompt budget (1280*4=5120), which is far too small
        # for a DPS/ladder teacher prompt that embeds a full 8192-token author trace -> the trace tail
        # (the final ```fol``` block) would be left-truncated away without any warning.
        tmax_len = getattr(self, "teacher_max_length", None)
        assert tmax_len, ("ProverQACollator.teacher_max_length was never set -- opsd_train.py must assign "
                          "collator.teacher_max_length = args.teacher_max_prompt before training.")
        if _mistral:
            # student_prompts/teacher_prompts are already token-id lists (correct control tokens).
            pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
            s_enc, s_lens, s_max = _trunc_pad(student_prompts, self.max_length, left=False, pad_id=pad_id)
            t_enc, t_lens, t_max = _trunc_pad(teacher_prompts, tmax_len, left=True, pad_id=pad_id)
        else:
            s_nopad = tok(student_prompts, padding=False, truncation=True, max_length=self.max_length)
            s_lens = [len(x) for x in s_nopad["input_ids"]]
            s_max = max(s_lens)
            s_enc = tok(student_prompts, padding="max_length", truncation=True, max_length=s_max,
                        return_tensors="pt")
            _old_side = tok.truncation_side
            tok.truncation_side = "left"   # keep the END of the teacher trace (the corrected FOL)
            t_nopad = tok(teacher_prompts, padding=False, truncation=True, max_length=tmax_len)
            t_lens = [len(x) for x in t_nopad["input_ids"]]
            t_max = max(t_lens)
            t_enc = tok(teacher_prompts, padding="max_length", truncation=True, max_length=t_max,
                        return_tensors="pt")
            tok.truncation_side = _old_side

        out = {
            "student_prompts": s_enc["input_ids"],
            "student_prompt_attention_mask": s_enc["attention_mask"],
            "student_prompt_length": s_max,
            "student_prompt_lengths_per_example": torch.tensor(s_lens),
            "teacher_prompts": t_enc["input_ids"],
            "teacher_prompt_attention_mask": t_enc["attention_mask"],
            "teacher_prompt_length": t_max,
            "teacher_prompt_lengths_per_example": torch.tensor(t_lens),
        }
        if getattr(self, "off_policy_static", False):
            # tokenize the static Gold-trace completions (no special tokens — they are the assistant body
            # that would otherwise be GENERATED), cap to max_completion, right-pad to the batch max.
            # NO silent default: max_completion is plumbed from opsd_train.py (--max-completion). A
            # fallback here is a silent-truncation trap -- if the plumbing ever breaks (stale
            # opsd_train.py on another box, a sync that omits it), training quietly truncates every
            # trace at the fallback and reports plausible numbers. Fail loudly instead.
            cmax = getattr(self, "max_completion", None)
            assert cmax, ("ProverQACollator.max_completion was never set -- opsd_train.py must assign "
                          "collator.max_completion = args.max_completion before training. Refusing to "
                          "guess a completion budget (see the unified 8192-token rule).")
            c_ids = tok(comps, padding=False, truncation=True, max_length=cmax,
                        add_special_tokens=False)["input_ids"]
            c_ids = [c if len(c) > 0 else [tok.eos_token_id or tok.pad_token_id] for c in c_ids]
            c_max = max(len(c) for c in c_ids)
            pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
            padded = [c + [pad] * (c_max - len(c)) for c in c_ids]
            out["static_completion_ids"] = torch.tensor(padded)
            out["static_completion_lengths"] = torch.tensor([len(c) for c in c_ids])
        return out
