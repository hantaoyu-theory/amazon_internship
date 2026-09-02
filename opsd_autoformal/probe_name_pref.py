#!/usr/bin/env python3
"""Q1 teacher-preference probe (direct mechanism test).

Hypothesis: OPD's coref-split arises because the gold-privileged teacher, scoring the
student's OWN rollout, pulls each mention toward the GOLD canonical predicate name even when
the student already committed a DIFFERENT name earlier -> it does not enforce consistency with
the established name, it enforces the canonical one -> a split.

Construction (controlled minimal pair): for a gold problem with a predicate G (has '_') used as
a functor in >=2 premises, we build the gold-privileged teacher prompt (gold FOL, with canonical
G, in context). We then feed the teacher a partial ```fol``` continuation in which the predicate
was ALREADY written as the non-canonical variant A = G without underscores, cut off exactly at
the point where the SECOND occurrence's functor must be written. We greedily continue and see:
  - does the teacher write the CANONICAL G (=> it drives a split with the established A), or
  - does it COPY the established A (=> it respects the in-context name, no split)?
We report canonical-rate = canonical / (canonical + copy), by teacher size. Higher canonical-rate
= stronger split-driving. If it falls with teacher size, larger critics copy the established name
more (explaining any per-error softening).
"""
import json, sys, os, re, argparse, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM_NOTE = ("You translate a natural-language logical-reasoning problem into first-order "
    "logic (FOL). Output ONE ```fol``` block: one formula per premise, then a final line "
    "`⊢ conclusion`. Use ∀ ∃ ∧ ∨ ¬ → ↔ ⊕, predicates "
    "like likes(Alice, Bob). Do NOT decide truth; just translate.")

def teacher_text(ctx, q, prem, concl):
    gold = "\n".join(prem) + f"\n⊢ {concl}"
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            f"(For your private verification only — a known-correct FOL formalization is:\n"
            f"```fol\n{gold}\n```\n)\n\n"
            "Now FORMALIZE the problem yourself, reasoning as a genuine derivation FROM THE "
            "NATURAL LANGUAGE — identify entities, predicates, quantifiers, connectives — "
            "as if you had NOT been shown the answer. Then output the final ```fol``` block.")

def teacher_text_nopriv(ctx, q, prem, concl):
    """CONTROL: same task prompt but WITHOUT the gold FOL (no canonical names shown)."""
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            "Now FORMALIZE the problem yourself, reasoning as a genuine derivation FROM THE "
            "NATURAL LANGUAGE — identify entities, predicates, quantifiers, connectives. "
            "Then output the final ```fol``` block.")

def eligible(prem):
    """return (G, A, first_idx, second_idx, cut) or None. G=canonical functor w/ '_' in >=2 premises."""
    funcs = {}
    for i, p in enumerate(prem):
        for m in re.finditer(r'([a-z][A-Za-z0-9_]*)\s*\(', p):
            funcs.setdefault(m.group(1), []).append(i)
    for G, idxs in funcs.items():
        if '_' not in G:
            continue
        prem_idxs = sorted(set(idxs))
        if len(prem_idxs) < 2:
            continue
        A = G.replace('_', '')
        if A == G:
            continue
        first_i, second_i = prem_idxs[0], prem_idxs[1]
        cut = prem[second_i].find(G + '(')
        if cut < 0:
            cut = re.search(rf'{re.escape(G)}\s*\(', prem[second_i]).start()
        return G, A, first_i, second_i, cut
    return None

def build_prefix(prem, G, A, second_i, cut):
    lines = []
    for i in range(second_i):
        lines.append(re.sub(rf'\b{re.escape(G)}\s*\(', A + '(', prem[i]))
    tail = prem[second_i][:cut]
    tail = re.sub(rf'\b{re.escape(G)}\s*\(', A + '(', tail)  # any earlier same-line occurrence
    return "```fol\n" + "\n".join(lines) + ("\n" if lines else "") + tail

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--test", default="data/proverqa_test.json")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--debug", type=int, default=0)
    ap.add_argument("--no_priv", action="store_true", help="control: no gold FOL in context")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    build = teacher_text_nopriv if a.no_priv else teacher_text
    T = json.load(open(a.test))
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    canon = copy = other = 0
    used = 0
    for r in T:
        if used >= a.n:
            break
        prem = r["gold_fol_premises"]; concl = r.get("gold_fol_conclusion", "") or ""
        e = eligible(prem)
        if not e:
            continue
        G, A, fi, si, cut = e
        prefix = build_prefix(prem, G, A, si, cut)
        msgs = [{"role": "user", "content": build(r["ctx"], r["q"], prem, concl)}]
        base = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        full = base + prefix
        ids = tok(full, return_tensors="pt").to("cuda:0")
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=16, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True).lstrip()
        cls = "canon" if gen.startswith(G) else ("copy" if gen.startswith(A) else "other")
        if cls == "canon": canon += 1
        elif cls == "copy": copy += 1
        else: other += 1
        used += 1
        if used <= a.debug:
            print(f"\n--- ex{used} id={r.get('id')} G='{G}' A='{A}' ---")
            print("prefix tail:", repr(prefix[-90:]))
            print("gen:", repr(gen[:60]), "=>", cls)
    tot = canon + copy
    rate = 100 * canon / tot if tot else 0
    res = dict(model=a.model, n=used, canon=canon, copy=copy, other=other, canon_rate=round(rate, 1))
    print("\nRESULT:", json.dumps(res))
    if a.out:
        json.dump(res, open(a.out, "w"))

if __name__ == "__main__":
    main()
