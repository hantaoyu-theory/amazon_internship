"""
Generate NL->FOL autoformalization trajectories on ProverQA (base or privileged teacher),
then curate each into Gold/Silver/Rejected (Sequent-Prover style) via verify.accept.

  --privileged : teacher sees the GOLD FOL (v1 anti-transcription framing).
  base         : student view (NL only).

Output JSONL rows: {id, difficulty, ctx, q, gold_answer, gold_fol, privileged, full_text,
                    label, pred, answer_correct, nontrivial, grounded}

Usage:
  python gen.py --split train --privileged --n 1200 --out results/traj_priv.jsonl
  python gen.py --split train --n 1200 --out results/traj_base.jsonl
"""
import argparse, json, os, sys
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "core"))
from verify import accept

SYSTEM = (
    "You translate a natural-language logical-reasoning problem into a first-order logic (FOL) "
    "formalization. You are given PREMISES (context) and a STATEMENT (the question's claim). "
    "Produce FOL for each premise and for the statement.\n"
    "Think step by step about the predicates, entities, quantifiers, and connectives, then output "
    "ONE ```fol ... ``` block: one FOL formula per premise (one per line), then a final line "
    "`⊢ <conclusion-FOL>` giving the FOL of the STATEMENT.\n"
    "Use standard FOL syntax: ∀ ∃ ∧ ∨ ¬ → ↔ ⊕ , predicates like likes(Alice, Bob), constants "
    "capitalized. Do NOT decide whether the statement is true — a solver does that. Just translate "
    "faithfully."
)


def _strip_q(q):
    """BARE_STMT=1: drop ProverQA's 'is the following statement true/false/uncertain?' preamble so
    the STATEMENT is the bare claim (removes the SYSTEM-vs-question contradiction). Default OFF."""
    if os.environ.get("BARE_STMT") != "1":
        return q
    import re as _re
    m = _re.search(r'true,?\s*false,?\s*or uncertain\?\s*(.*)$', q, _re.I | _re.S)
    return (m.group(1).strip() if m else q.strip())


def user_base(ctx, q):
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def user_priv(ctx, q, gold_fol_premises, gold_fol_conclusion):
    gold = "\n".join(gold_fol_premises) + f"\n⊢ {gold_fol_conclusion}"
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            f"(For your private verification only — a known-correct FOL formalization is:\n"
            f"```fol\n{gold}\n```\n"
            f"Notice that we add ⊢ before the STATEMENT formalization to indicate that this is the "
            f"STATEMENT translation.\n)\n\n"
            "Now FORMALIZE the problem yourself. Write your reasoning as a genuine derivation FROM "
            "THE NATURAL LANGUAGE: identify entities, predicates, quantifiers, connectives — exactly "
            "as if you had NOT been shown the answer. Your reasoning must NOT mention 'the reference', "
            "'the answer', or that you were shown anything; a reader seeing only the NL must be able "
            "to follow every step. Then output the final ```fol``` block.")


def user_priv_gold_xor(ctx, q, gold_fol_premises, gold_fol_conclusion):
    """GOLD + XOR-clarification privileged-teacher prompt for TRACE GENERATION: byte-identical to
    user_priv (the plain-gold trace prompt) plus the verbatim directive to render an exclusive-or
    relationship as ⊕, inserted right before 'Now FORMALIZE'. NO vocab reinforcement (that is the
    gold_vocab_xor hint). Pairs with the collator's _teacher_text_gold_xor scoring context so a
    gold_xor SFT cell differs from the gold SFT baseline ONLY by this one XOR line."""
    gold = "\n".join(gold_fol_premises) + f"\n⊢ {gold_fol_conclusion}"
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            f"(For your private verification only — a known-correct FOL formalization is:\n"
            f"```fol\n{gold}\n```\n"
            f"Notice that we add ⊢ before the STATEMENT formalization to indicate that this is the "
            f"STATEMENT translation.\n)\n\n"
            "You should translate XOR relationship into ⊕.\n\n"
            "Now FORMALIZE the problem yourself. Write your reasoning as a genuine derivation FROM "
            "THE NATURAL LANGUAGE: identify entities, predicates, quantifiers, connectives — exactly "
            "as if you had NOT been shown the answer. Your reasoning must NOT mention 'the reference', "
            "'the answer', or that you were shown anything; a reader seeing only the NL must be able "
            "to follow every step. Then output the final ```fol``` block.")


def user_priv_gold_coref(ctx, q, gold_fol_premises, gold_fol_conclusion):
    """GOLD + coref-consistency privileged-teacher prompt (trace gen): byte-identical to user_priv_gold_xor
    but with the consistent-naming directive instead of the XOR line. Tests whether the coref hint
    counteracts the coreference-split that gold privilege INDUCES. Pairs with _teacher_text_gold_coref."""
    gold = "\n".join(gold_fol_premises) + f"\n⊢ {gold_fol_conclusion}"
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            f"(For your private verification only — a known-correct FOL formalization is:\n"
            f"```fol\n{gold}\n```\n"
            f"Notice that we add ⊢ before the STATEMENT formalization to indicate that this is the "
            f"STATEMENT translation.\n)\n\n"
            "Use one fixed predicate name per concept for the entire problem; once you name a property "
            "or relation, reuse that exact spelling everywhere — never introduce a spelling or "
            "morphological variant of a predicate you already used.\n\n"
            "Now FORMALIZE the problem yourself. Write your reasoning as a genuine derivation FROM "
            "THE NATURAL LANGUAGE: identify entities, predicates, quantifiers, connectives — exactly "
            "as if you had NOT been shown the answer. Your reasoning must NOT mention 'the reference', "
            "'the answer', or that you were shown anything; a reader seeing only the NL must be able "
            "to follow every step. Then output the final ```fol``` block.")


def user_base_xor(ctx, q):
    """BASE + XOR-clarification prompt for TRACE GENERATION: byte-identical to user_base (the plain
    no-privilege trace prompt) PLUS the verbatim XOR directive, and nothing else — no gold FOL, no
    vocab. The ONLY privilege is the XOR translation rule. Pairs with the collator's
    _teacher_text_base_xor so a base_xor cell differs from the base baseline ONLY by this one line."""
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            "You should translate XOR relationship into ⊕.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def user_base_fadrop(ctx, q):
    """BASE + universal-quantifier-retention directive (the ∀-drop hint): byte-identical to user_base
    plus ONE line telling the model to keep an explicit ∀ on general rules. Pairs with the collator's
    _teacher_text_base_fadrop so a base_fadrop cell differs from the base baseline ONLY by this line."""
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            "Formalize every general rule (a statement about all, every, any, or each individual) with "
            "an explicit universal quantifier over a variable, e.g. ∀x (P(x) → Q(x)); never ground a "
            "general rule to one specific named individual.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def user_base_verify(ctx, q):
    """BASE + self-verification/repair directive (the under-commitment hint): byte-identical to
    user_base plus ONE instruction telling the model to check its FOL entails a definite verdict and
    fix a dropped/mis-translated premise if not. Pairs with the collator's _teacher_text_base_verify;
    differs from the base baseline ONLY by this line. Tests whether a self-check instruction recovers
    the translation-completeness (commit-rate) that gold supplies."""
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            "After drafting the formalization, examine it: verify that the premise formulas actually "
            "entail a definite verdict (True or False) on the statement. If the statement is not "
            "derivable, find the premise you dropped or mis-translated and correct it so the derivation "
            "resolves — do not settle for an undecided answer.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def user_base_fadrop_think(ctx, q):
    """BASE + ∀-retention as a THINK-ALOUD directive: unlike user_base_fadrop (silent compliance),
    this forces the teacher to VERBALIZE the rule in its reasoning for each universal, so the student
    (which distills the reasoning tokens) learns the rule rather than reverse-engineering it from
    quantifier-shaped FOL. Pairs with _teacher_text_base_fadrop_think."""
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            "As you translate, for each general statement (about all, every, each, or any individual) add "
            "ONE short parenthetical noting it is universal, e.g. \"(universal rule: ∀x (A(x) → B(x)))\", "
            "then move on — keep the rest of your reasoning brief and focused on the derivation.\n\n"
            "You MUST finish with the complete formalization as a single ```fol code block: every premise "
            "formula, then `⊢ conclusion`.")


def user_base_symcopy(ctx, q):
    """autonomous search: verbatim predicate-symbol copying (safe anti-coref; targets pluralization chain-breaks)."""
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            "Treat every capitalized predicate as a fixed symbol and copy it exactly each time it appears "
            "— never pluralize it or change its spelling (write Sterpus(x) everywhere, never Sterpuses(x)); "
            "give the statement the exact predicate symbol the premises use.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def user_base_chain(ctx, q):
    """autonomous search: ∀-retention + verbatim predicate copying combined (the two biggest ProntoQA chain-breakers)."""
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            "Keep an explicit universal quantifier on every general rule, e.g. ∀x (X(x) → Y(x)); and copy "
            "each predicate symbol exactly wherever it recurs — never pluralize or alter it — so the rules "
            "chain to the conclusion.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def user_base_combo(ctx, q):
    """autonomous search wave2: curated non-backfiring stack (∀-retention + verbatim copy + valid-syntax)."""
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            "Follow all three rules: (1) keep an explicit universal quantifier on every general rule, "
            "∀x (X(x) → Y(x)); (2) copy each predicate symbol exactly wherever it recurs — never pluralize "
            "or alter it; (3) output only well-formed FOL — balanced parentheses, atoms as name(args), no prose.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def user_base_derive(ctx, q):
    """autonomous search wave2: connectivity/chaining directive (targets deep multi-hop chain failures)."""
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            "Make the conclusion derivable: every predicate used in the conclusion must connect through the "
            "premise rules back to the stated facts about the named individual, so keep predicate names "
            "identical across premises and conclusion and retain each rule's quantifier, so every link chains.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def user_base_complete(ctx, q):
    """autonomous search: premise-completeness (targets dropped/merged premises that break the chain)."""
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            "Formalize every premise as its own separate formula and include all of them — do not skip, "
            "merge, or paraphrase any premise; then give the conclusion.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def user_base_complete_ground(ctx, q):
    """wave5: completeness + ground the named individual's base facts (a common dropped-premise locus)."""
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            "Formalize every premise (skip or merge nothing); in particular write each stated fact about a "
            "named individual as a ground atom, e.g. Dumpus(polly), and never omit these base facts. Then give the conclusion.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def user_base_complete_neg(ctx, q):
    """wave5: completeness + negation fidelity."""
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            "Formalize every premise (skip or merge nothing), preserving every negation exactly — translate "
            "'not' or 'no' as ¬. Then give the conclusion.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def user_base_complete_nohalluc(ctx, q):
    """wave5: completeness + no hallucinated predicates."""
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            "Formalize every premise (skip or merge nothing), using only predicates and names that appear in "
            "the premises — never introduce a predicate that is not stated. Then give the conclusion.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def user_base_goldshape(ctx, q):
    """wave5: mimic gold's structural shape (∀-implication rules + ground-atom facts), no content given."""
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            "Use this exact shape: write each general rule as ∀x (P(x) → Q(x)) on its own line, each stated "
            "fact as a ground atom name(args), one formula per premise, then `⊢ conclusion`.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def user_base_complete_concise(ctx, q):
    """wave5: completeness + brevity (avoid the verbosity that sank derive/all5)."""
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            "Formalize every premise (skip or merge nothing). Keep your reasoning brief and produce the FOL "
            "block promptly rather than deliberating at length. Then give the conclusion.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def user_base_groundfacts(ctx, q):
    """wave5: ground-facts alone (state every base fact about the individual)."""
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            "List every stated fact about each named individual as a ground atom, e.g. Dumpus(polly), and "
            "never omit one; then the rules and the conclusion.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def user_base_onepremise(ctx, q):
    """wave4: strict 1:1 premise->formula mapping (strongest completeness variant)."""
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            "Write exactly one FOL formula for each premise, in the order given — a strict one-to-one "
            "mapping — then `⊢ conclusion`. Never drop, merge, split, reorder, or invent a premise.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def user_base_complete_derive(ctx, q):
    """wave4: completeness + connectivity/chaining."""
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            "Formalize every premise as its own formula (skip or merge nothing), and ensure the conclusion's "
            "predicate connects back through the rules to the named individual's facts — keep predicate names "
            "identical across premises and conclusion so the chain links.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def user_base_maxfmt(ctx, q):
    """wave4: kitchen sink — completeness + ∀ + parens + consistent naming + valid syntax."""
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            "Formalize every premise as its own formula (skip/merge nothing); keep an explicit ∀ on every "
            "general rule; fully parenthesize so precedence is explicit; use each predicate name exactly and "
            "consistently (never a spelling/plural variant); and output only well-formed FOL. Then give the conclusion.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def user_base_complete_fa(ctx, q):
    """wave3: the two winning signals combined — premise completeness + ∀-retention."""
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            "Formalize every premise as its own separate formula — do not skip, merge, or paraphrase any "
            "premise — and write every general rule with an explicit universal quantifier, ∀x (X(x) → Y(x)). "
            "Then give the conclusion.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def user_base_complete_all(ctx, q):
    """wave3: completeness + safe formatting (∀-retention + full parenthesization + valid-syntax; no naming rule)."""
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            "Formalize every premise as its own separate formula (do not skip, merge, or paraphrase any); "
            "write every general rule with an explicit ∀x (X(x) → Y(x)); fully parenthesize so precedence is "
            "explicit; and output only well-formed FOL — balanced parentheses, atoms as name(args), no prose. "
            "Then give the conclusion.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def user_base_faithful(ctx, q):
    """wave3: single high-level completeness+fidelity directive — the dataset-general form of gold."""
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            "Produce a complete and faithful FOL translation: include a formula for every premise and the "
            "statement, preserve each predicate name and quantifier exactly as stated, and make sure the "
            "statement is decidable from the premises.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def user_base_fascope(ctx, q):
    """BASE + precedence-parenthesization directive (the ∀-scope hint). Pairs with the collator's
    _teacher_text_base_fascope; differs from the base baseline ONLY by this one line."""
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            "Fully parenthesize so operator precedence is explicit: never leave ∧, ∨, or ⊕ ungrouped "
            "next to →; write (A(x) ∧ B(x)) → C(x), not A(x) ∧ B(x) → C(x).\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def user_base_coref(ctx, q):
    """BASE + consistent-naming directive (the coref-split hint). Pairs with the collator's
    _teacher_text_base_coref; differs from the base baseline ONLY by this one line."""
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            "Use one fixed predicate name per concept for the entire problem; once you name a property "
            "or relation, reuse that exact spelling everywhere — never introduce a spelling or "
            "morphological variant of a predicate you already used.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def user_base_verbatim(ctx, q):
    """BASE + verbatim-transcription directive (the ProntoQA name-copy hint). Pairs with the collator's
    _teacher_text_base_verbatim; differs from the base baseline ONLY by this one line."""
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            "Copy every predicate and entity name verbatim from the premises — character for character, "
            "exact spelling — and reuse that identical spelling everywhere it appears, including the "
            "conclusion; these names are arbitrary nonce-words, so never regularize, abbreviate, "
            "pluralize, or otherwise alter a name.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def user_base_syntax(ctx, q):
    """BASE + valid-syntax directive (the Unparseable hint). Pairs with the collator's
    _teacher_text_base_syntax; differs from the base baseline ONLY by this one line."""
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            "Output only well-formed first-order logic: balanced parentheses, every atom written as "
            "name(args), and no English words, set notation, or undefined symbols inside a formula.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def user_base_xor_syntax(ctx, q):
    """BASE + BOTH the XOR-clarification and valid-syntax directives (the combined hint). The two
    directive lines are byte-identical to user_base_xor and user_base_syntax; pairs with the collator's
    _teacher_text_base_xor_syntax so a base_xor_syntax cell differs from base by ONLY these two lines."""
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            "You should translate XOR relationship into ⊕.\n\n"
            "Output only well-formed first-order logic: balanced parentheses, every atom written as "
            "name(args), and no English words, set notation, or undefined symbols inside a formula.\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def user_base_all5(ctx, q):
    """BASE + ALL FIVE instruction directives stacked (Unpars + XOR + ∀-drop + ∀-scope + Coref). Every
    directive line is byte-identical to its single-hint function above; pairs with the collator's
    _teacher_text_base_all5. Tests whether combining the five single-fault instructions (which each
    fix one fault but leave the multi-fault ProverQA errors unsolved) recovers gold's value."""
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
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


def user_priv_skeleton(ctx, q, gold_fol_premises, gold_fol_conclusion):
    """SELF-DISTILLATION privilege = SKELETON ONLY (no gold): the privileged student sees the gold FOL's
    STRUCTURE with predicate names hidden (P1,P2,…) and must recover the grounding itself. NO gold names."""
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "opsd_core"))
    from proverqa_collator import _skeletonize
    skel = _skeletonize(gold_fol_premises, gold_fol_conclusion)
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            f"(For your private guidance only — the STRUCTURE of a correct formalization (predicate names "
            f"hidden as P1,P2,…; operators/quantifiers/entities shown) is:\n```\n{skel}\n```\n"
            f"You must recover which real predicate each P# denotes from the natural language.)\n\n"
            "Now FORMALIZE the problem yourself. Write your reasoning as a genuine derivation FROM "
            "THE NATURAL LANGUAGE: identify entities, predicates, quantifiers, connectives — exactly "
            "as if you had NOT been shown the structure. Your reasoning must NOT mention 'the hint', "
            "'the structure', or that you were shown anything; a reader seeing only the NL must be able "
            "to follow every step. Then output the final ```fol``` block.")


def user_priv_vocab(ctx, q, gold_fol_premises, gold_fol_conclusion):
    """SELF-DISTILLATION privilege = VOCAB ONLY (no gold): the privileged student sees the SET of predicate
    names (no structure/binding) and must recover the logical form itself. NO gold structure."""
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "opsd_core"))
    from proverqa_collator import _vocab
    vocab = _vocab(gold_fol_premises, gold_fol_conclusion)
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            f"(For your private guidance only — the PREDICATES a correct formalization uses (as an "
            f"unordered set, no structure) are:\n{vocab}\n"
            f"You must recover the logical FORM — quantifiers, connectives, which predicate binds what — "
            f"from the natural language.)\n\n"
            "Now FORMALIZE the problem yourself. Write your reasoning as a genuine derivation FROM "
            "THE NATURAL LANGUAGE: identify entities, predicates, quantifiers, connectives — exactly "
            "as if you had NOT been shown the predicates. Your reasoning must NOT mention 'the hint', "
            "'the predicates', or that you were shown anything; a reader seeing only the NL must be able "
            "to follow every step. Then output the final ```fol``` block.")


def user_priv_answer(ctx, q, gold_answer):
    """PRIVILEGE = the gold VERDICT only (True/False/Unknown), NOT the gold FOL. The teacher knows the answer
    and can rationalize its FOL backward toward it -> inflates z3-accuracy via a NON-transferable shortcut,
    while producing a clean groundable FOL trace (no skeleton P1-garbage). Contrast with vocab (no answer,
    must genuinely translate). Output shape identical to vocab so distillation is comparable."""
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            f"(For your private guidance only — the correct final VERDICT for this problem is: {gold_answer}. "
            f"Use it to check your work.)\n\n"
            "Now FORMALIZE the problem yourself. Write your reasoning as a genuine derivation FROM "
            "THE NATURAL LANGUAGE: identify entities, predicates, quantifiers, connectives — exactly "
            "as if you had NOT been shown the verdict. Your reasoning must NOT mention 'the hint', "
            "'the verdict', or that you were shown anything; a reader seeing only the NL must be able "
            "to follow every step. Then output the final ```fol``` block.")


def user_priv_mapping(ctx, q, gold_fol_premises, gold_fol_conclusion):
    """SELF-DISTILLATION privilege = SENTENCE->FOL MAPPING: the gold FOL aligned per NL sentence. Same
    info as gold, presented compositionally (targets structure errors). Derived from gold only."""
    import re as _re
    sents=[s for s in _re.split(r'(?<=[.])\s+', ctx.strip()) if s.strip()]
    lines=[]
    for s,f in zip(sents, gold_fol_premises):
        lines.append(f'Formalize "{s}"  to  {f}')
    for f in gold_fol_premises[len(sents):]:
        lines.append(f'Formalize (additional premise)  to  {f}')
    mapping="\n".join(lines)
    # MAPPING-v3 ("Formalize X to Y" phrasing; conclusion line explicitly flags the leading ⊢ as the
    # STATEMENT marker). SAME INFO as gold, presented per-sentence; targets the missing/misplaced-⊢ error.
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            f"(For your private guidance only — here is which formula each PREMISE sentence maps to:\n{mapping}\n"
            f'Formalize "{_strip_q(q)}" to ⊢ {gold_fol_conclusion}. Notice that there is a ⊢ at the '
            f"beginning because this is a STATEMENT)\n\n"
            "Now FORMALIZE the problem yourself. Write your reasoning as a genuine derivation FROM "
            "THE NATURAL LANGUAGE: identify entities, predicates, quantifiers, connectives — exactly "
            "as if you had NOT been shown the mapping. Your reasoning must NOT mention 'the hint', "
            "'the mapping', or that you were shown anything; a reader seeing only the NL must be able "
            "to follow every step. Then output the final ```fol``` block: one formula per premise line, "
            "then a single final `⊢ <conclusion>` line.")


def user_priv_ladder(ctx, q, author_full_text):
    """LADDER privilege: the +N-size AUTHOR model's FULL reasoning trace (its <think> + ```fol```) shown as
    a reference solution. The privileged 1.7B student re-derives its OWN trace after seeing it. BARE-gated q."""
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            f"(For your private guidance only — here is a reference solution to this problem:\n"
            f"=== Reference Solution Begin ===\n{author_full_text}\n=== Reference Solution End ===\n)\n\n"
            "Now FORMALIZE the problem yourself. Write your reasoning as a genuine derivation FROM "
            "THE NATURAL LANGUAGE: identify entities, predicates, quantifiers, connectives — exactly "
            "as if you had NOT been shown the reference. Your reasoning must NOT mention 'the reference', "
            "'the solution', or that you were shown anything; a reader seeing only the NL must be able "
            "to follow every step. Then output the final ```fol``` block: one formula per premise line, "
            "then a single final `⊢ <conclusion>` line.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-14B")
    ap.add_argument("--split", default="train", choices=["train", "test"])
    ap.add_argument("--data", default=None, help="explicit dataset path (overrides --split's proverqa default; "
                    "e.g. data/proofwriter_gold_train.json for the cross-dataset check)")
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--privileged", action="store_true")
    ap.add_argument("--hint", default=None, choices=["skeleton", "vocab", "mapping", "ladder", "answer", "gold_xor", "base_xor", "base_fadrop", "base_fadrop_think", "base_symcopy", "base_chain", "base_complete", "base_combo", "base_derive", "base_complete_fa", "base_complete_all", "base_faithful", "base_onepremise", "base_complete_derive", "base_maxfmt", "base_complete_ground", "base_complete_neg", "base_complete_nohalluc", "base_goldshape", "base_complete_concise", "base_groundfacts", "base_verify", "base_fascope", "base_coref", "base_verbatim", "base_syntax", "base_xor_syntax", "base_all5", "gold_coref"],
                    help="SELF-DISTILLATION privilege other than gold: condition generation on the SKELETON "
                         "(structure only, names hidden), VOCAB (predicate set only), MAPPING, or LADDER "
                         "(a +N author model's full reasoning trace via --author-traj). Implies --privileged.")
    ap.add_argument("--author-traj", default=None,
                    help="LADDER only: JSONL of the +N author model's traces (needs ctx,q,full_text); "
                         "joined by (ctx,q). Shown to the privileged student as the reference solution.")
    ap.add_argument("--max-new", type=int, default=8192)   # UNIFIED gen/eval budget (was 4096; 4096 truncated ~8%)
    ap.add_argument("--thinking", action="store_true", default=True)
    ap.add_argument("--no-thinking", dest="thinking", action="store_false")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=-1, help="top-k truncation (-1=off; SSD uses 10 at T_train=2.0)")
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--n-samples", type=int, default=1, help="samples per prompt (SSD: N>=1; N=1 suffices)")
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--rep-penalty", type=float, default=1.0, help="vLLM repetition_penalty (1.0=off; ~1.15 kills the degenerate line-repetition loops non-reasoning models like Phi-3 fall into)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tp", type=int, default=1, help="tensor_parallel_size (e.g. 2 for 32B)")
    ap.add_argument("--enforce-eager", action="store_true", default=False,
                    help="disable torch.compile/CUDA-graph capture (REQUIRED for Gemma-4)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default=None, help="data-parallel shard 'i/N': this process handles rows [i::N]. "
                    "Run N processes (one per GPU) with i=0..N-1, then concatenate the N out files.")
    args = ap.parse_args()

    _data = args.data or f"data/proverqa_{args.split}.json"
    items = json.load(open(_data))[:args.n]
    if args.shard:
        _i, _N = (int(x) for x in args.shard.split("/"))
        items = items[_i::_N]
        print(f"[shard {_i}/{_N}] handling {len(items)} rows")

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(args.model)
    # NOTE: the vLLM engine is constructed AFTER the prompts are built (below), so max_model_len can be
    # sized from the MEASURED longest prompt. The old static `args.max_new + 4096` silently capped the
    # completion budget below --max-new whenever a prompt exceeded 4096 tokens -- which is exactly the
    # DPS/ladder case (the prompt embeds the author's entire 8192-token trace): 40% of self-ladder
    # prompts were over 4096, the longest was 8754, leaving only 3534 output tokens instead of 8192.

    if args.hint:
        args.privileged = True   # hint modes are privileged (just a non-gold privilege)
    author = {}
    if args.hint == "ladder":
        assert args.author_traj, "--hint ladder requires --author-traj (the +N author model's traces)"
        for line in open(args.author_traj):
            r = json.loads(line)
            author[(r["ctx"], r["q"])] = r["full_text"]
        print(f"[ladder] loaded {len(author)} author traces from {args.author_traj}")
    # OPSD-PAPER-STYLE prompts (env-gated; default OFF = canonical behavior untouched for inst2/inst3).
    OPSD_STYLE = os.environ.get("OPSD_PROMPT_STYLE") == "opsd"
    if OPSD_STYLE:
        import prompts_opsd_style as PS
    KK = os.environ.get("KK_TASK") == "1"
    if KK:
        import kk_task as _KK
    DIRECTQA = os.environ.get("DIRECTQA") == "1"
    if DIRECTQA:
        import directqa as _DQ
    chats = []
    for it in items:
        gp, gc = it["gold_fol_premises"], it["gold_fol_conclusion"]
        if KK:
            # KK: gold priv = puzzle + solution (rationalize); ladder = puzzle + author trace; base = puzzle.
            # user-only (NO system turn) to MATCH the training collator.
            if args.hint == "ladder":
                u = _KK.student_text(it["ctx"]) + (
                    f"\n\nHere is reference reasoning from another solver:\n{author.get((it['ctx'], it['q']), '')}\n\n"
                    "Using it as a hint, work out the answer with your OWN reasoning, then give the final answer "
                    "in the exact format requested above. Do NOT mention the reference.")
            elif args.privileged:        u = _KK.gold_text(it["ctx"], it["gold_answer"])
            else:                        u = _KK.student_text(it["ctx"])
            chats.append([{"role": "user", "content": u}])
        elif DIRECTQA:
            # direct-QA (user-only, no ```fol```): gold = teacher shown the verdict; ladder = student sees
            # an author's trace and RE-DERIVES; base = plain student view. (ladder MUST be handled here or
            # the DPS re-derivation ignores the teacher trace and collapses to a base rollout.)
            if args.hint == "ladder":
                u = _DQ.student_text(it["ctx"], it["q"]) + (
                    f"\n\nHere is reference reasoning from another solver:\n{author.get((it['ctx'], it['q']), '')}\n\n"
                    "Using it as a hint, work out the verdict with your OWN step-by-step reasoning, then end "
                    "with the final line exactly ANSWER: True/False/Unknown. Do NOT mention the reference.")
            elif args.privileged:
                u = _DQ.gold_text(it["ctx"], it["gold_answer"], it["q"])
            else:
                u = _DQ.student_text(it["ctx"], it["q"])
            chats.append([{"role": "user", "content": u}])
        elif OPSD_STYLE:
            # single-message (spec folded into user); no separate system turn
            if args.hint == "skeleton":  u = PS.user_priv_skeleton(it["ctx"], it["q"], gp, gc)
            elif args.hint == "vocab":   u = PS.user_priv_vocab(it["ctx"], it["q"], gp, gc)
            elif args.hint == "mapping": u = PS.user_priv_mapping(it["ctx"], it["q"], gp, gc)
            elif args.hint == "answer":  u = user_priv_answer(it["ctx"], it["q"], it["gold_answer"])
            elif args.privileged:        u = PS.user_priv_gold(it["ctx"], it["q"], gp, gc)
            else:                        u = PS.user_base(it["ctx"], it["q"])
            chats.append([{"role": "user", "content": u}])
        else:
            if args.hint == "skeleton":  u = user_priv_skeleton(it["ctx"], it["q"], gp, gc)
            elif args.hint == "vocab":   u = user_priv_vocab(it["ctx"], it["q"], gp, gc)
            elif args.hint == "mapping": u = user_priv_mapping(it["ctx"], it["q"], gp, gc)
            elif args.hint == "answer":  u = user_priv_answer(it["ctx"], it["q"], it["gold_answer"])
            elif args.hint == "ladder":  u = user_priv_ladder(it["ctx"], it["q"], author.get((it["ctx"], it["q"]), ""))
            elif args.hint == "gold_xor": u = user_priv_gold_xor(it["ctx"], it["q"], gp, gc)
            elif args.hint == "gold_coref": u = user_priv_gold_coref(it["ctx"], it["q"], gp, gc)
            elif args.hint == "base_xor": u = user_base_xor(it["ctx"], it["q"])
            elif args.hint == "base_fadrop": u = user_base_fadrop(it["ctx"], it["q"])
            elif args.hint == "base_fadrop_think": u = user_base_fadrop_think(it["ctx"], it["q"])
            elif args.hint == "base_symcopy": u = user_base_symcopy(it["ctx"], it["q"])
            elif args.hint == "base_chain": u = user_base_chain(it["ctx"], it["q"])
            elif args.hint == "base_complete": u = user_base_complete(it["ctx"], it["q"])
            elif args.hint == "base_combo": u = user_base_combo(it["ctx"], it["q"])
            elif args.hint == "base_derive": u = user_base_derive(it["ctx"], it["q"])
            elif args.hint == "base_complete_fa": u = user_base_complete_fa(it["ctx"], it["q"])
            elif args.hint == "base_complete_all": u = user_base_complete_all(it["ctx"], it["q"])
            elif args.hint == "base_faithful": u = user_base_faithful(it["ctx"], it["q"])
            elif args.hint == "base_onepremise": u = user_base_onepremise(it["ctx"], it["q"])
            elif args.hint == "base_complete_derive": u = user_base_complete_derive(it["ctx"], it["q"])
            elif args.hint == "base_maxfmt": u = user_base_maxfmt(it["ctx"], it["q"])
            elif args.hint == "base_complete_ground": u = user_base_complete_ground(it["ctx"], it["q"])
            elif args.hint == "base_complete_neg": u = user_base_complete_neg(it["ctx"], it["q"])
            elif args.hint == "base_complete_nohalluc": u = user_base_complete_nohalluc(it["ctx"], it["q"])
            elif args.hint == "base_goldshape": u = user_base_goldshape(it["ctx"], it["q"])
            elif args.hint == "base_complete_concise": u = user_base_complete_concise(it["ctx"], it["q"])
            elif args.hint == "base_groundfacts": u = user_base_groundfacts(it["ctx"], it["q"])
            elif args.hint == "base_verify": u = user_base_verify(it["ctx"], it["q"])
            elif args.hint == "base_fascope": u = user_base_fascope(it["ctx"], it["q"])
            elif args.hint == "base_coref": u = user_base_coref(it["ctx"], it["q"])
            elif args.hint == "base_verbatim": u = user_base_verbatim(it["ctx"], it["q"])
            elif args.hint == "base_syntax": u = user_base_syntax(it["ctx"], it["q"])
            elif args.hint == "base_xor_syntax": u = user_base_xor_syntax(it["ctx"], it["q"])
            elif args.hint == "base_all5": u = user_base_all5(it["ctx"], it["q"])
            elif args.privileged:        u = user_priv(it["ctx"], it["q"], gp, gc)
            else:                        u = user_base(it["ctx"], it["q"])
            chats.append([{"role": "system", "content": SYSTEM}, {"role": "user", "content": u}])
    # Mistral (mistral_common tokenizer): the tokenize=False -> string -> vLLM re-tokenize path encodes
    # control tokens ([SYSTEM_PROMPT]/[INST]) as LITERAL TEXT (broken). Emit token-ids instead. Gated on
    # model name so the Qwen path is byte-identical.
    _MISTRAL = any(k in args.model.lower() for k in ("ministral", "mistral"))
    if _MISTRAL:
        def _mistral_ids(c):
            r = tok.apply_chat_template(c, tokenize=True, add_generation_prompt=True)
            if not isinstance(r, list):          # BatchEncoding/dict
                r = r["input_ids"]
            if r and isinstance(r[0], list):      # batched -> single row
                r = r[0]
            return list(r)
        prompt_ids = [_mistral_ids(c) for c in chats]
        prompts = None
        _plens = [len(x) for x in prompt_ids]
    else:
        prompts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=args.thinking) for c in chats]
        # ---- size the KV window to the MEASURED prompts so --max-new is honoured for EVERY row ----
        _plens = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts]
    _pmax = max(_plens)
    _need = _pmax + args.max_new + 64                      # +64 slack for template/BOS accounting
    from transformers import AutoConfig
    _cfg = AutoConfig.from_pretrained(args.model)
    _window = getattr(_cfg, "max_position_embeddings", None) or _need
    assert _need <= _window, (
        f"prompt({_pmax}) + max_new({args.max_new}) = {_need} exceeds the model's context window "
        f"({_window}); refusing to run because vLLM would silently truncate the completion.")
    print(f"[budget] longest prompt {_pmax} tok | max_new {args.max_new} | max_model_len {_need} "
          f"(window {_window}) | prompts>4096: {sum(l > 4096 for l in _plens)}/{len(_plens)}")

    llm = LLM(model=args.model, gpu_memory_utilization=args.gpu_mem, seed=args.seed,
              max_model_len=_need, tensor_parallel_size=args.tp,
              disable_custom_all_reduce=(args.tp > 1), enforce_eager=args.enforce_eager)
    sp = SamplingParams(n=args.n_samples, temperature=args.temperature, top_p=args.top_p,
                        top_k=args.top_k, max_tokens=args.max_new, repetition_penalty=args.rep_penalty)
    if _MISTRAL:
        from vllm import TokensPrompt
        _inputs = [TokensPrompt(prompt_token_ids=x) for x in prompt_ids]
    else:
        _inputs = prompts
    outs = llm.generate(_inputs, sp)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    counts = {"Gold": 0, "Silver": 0, "Rejected": 0}
    with open(args.out, "w") as f:
        _accept = (__import__("kk_task").accept if os.environ.get("KK_TASK") == "1" else (__import__("directqa").accept if os.environ.get("DIRECTQA") == "1" else accept))
        for it, o in zip(items, outs):
            for samp in o.outputs:                      # n_samples>=1: write every sample (SSD keeps ALL raw)
                text = samp.text
                a = _accept(text, it["gold_answer"], it["ctx"])
                counts[a["label"]] += 1
                rec = {"id": it["id"], "difficulty": it["difficulty"], "ctx": it["ctx"], "q": it["q"],
                       "gold_answer": it["gold_answer"],
                       "gold_fol_premises": it["gold_fol_premises"],
                       "gold_fol_conclusion": it["gold_fol_conclusion"],
                       "privileged": args.privileged, "full_text": text,
                       **{k: a[k] for k in ["label", "pred", "answer_correct", "nontrivial", "grounded"]}}
                f.write(json.dumps(rec) + "\n")
    n = len(items)
    correct = counts["Gold"] + counts["Silver"]   # Silver/Gold both require answer-correct
    print(f"[gen] {n} traj | priv={args.privileged} | "
          f"Gold {counts['Gold']} Silver {counts['Silver']} Rejected {counts['Rejected']} | "
          f"answer-correct {correct}/{n} = {correct/n:.1%} -> {args.out}")


if __name__ == "__main__":
    main()
