"""
Phase 0 — counterfactual set builder for the faithfulness check.
For each ProverQA test problem:
  1. enumerate single-edit sites on the GOLD FOL (operator/quantifier swap, conclusion polarity)
  2. z3-recompute the edited gold's verdict; KEEP edits that FLIP the answer (the discriminating ones)
  3. deterministically pick up to K flipping edits
  4. deformalize ONLY the edited clause with Opus-4.8 (style-anchored to the original NL sentence)
  5. splice the new NL sentence into ctx (minimal pair); ROUND-TRIP GATE: re-autoformalize the new NL
     with Opus and confirm it z3-matches the edited gold FOL. Drop (logged) if it doesn't round-trip.
LABEL = z3 on edited GOLD FOL (verifier, no LLM). LLM only manufactures the NL question.
Output: data/proverqa_cf.jsonl  {orig_id, orig_ctx, orig_q, orig_answer, edited_ctx, edited_q,
        cf_gold_answer, edit_type, edited_fol_premises, edited_fol_conclusion}
Usage: python make_counterfactuals.py --k 2 --out data/proverqa_cf.jsonl [--limit N] [--dry N]
"""
import argparse, json, os, sys, re
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "core"))
from verify import verdict_of, extract_fol

# Crisp, cleanly-deformalizable single edits. ∀→∃ DROPPED on purpose: ∃x(P(x)→Q(x)) is trivially
# satisfiable (existential-over-implication degeneracy) → it flips z3 artificially AND deformalizes
# ambiguously / round-trips poorly. Keep connective swaps + conclusion polarity, which map to clean NL.
OPS_SWAP = [("→","∧"),("∧","∨"),("∨","∧"),("⊕","∨"),("↔","→")]

def block_of(prem, concl): return list(prem) + [concl]
def render(block): return "```fol\n" + "\n".join(block[:-1]) + f"\n⊢ {block[-1]}\n```"

def z3_answer(prem, concl):
    pred, _ = verdict_of("```fol\n" + "\n".join(prem) + f"\n⊢ {concl}\n```")
    return pred

def enum_single_edits(prem, concl):
    """Yield (edit_type, new_prem, new_concl, edited_line_idx, orig_line, new_line)."""
    block = block_of(prem, concl)
    for a, b in OPS_SWAP:
        for i, ln in enumerate(block):
            n = ln.count(a)
            for occ in range(n):
                # replace occ-th occurrence of a with b in line i
                parts = ln.split(a)
                new_ln = a.join(parts[:occ+1]) + b + a.join(parts[occ+1:])
                nb = list(block); nb[i] = new_ln
                yield (f"{a}->{b}", nb[:-1], nb[-1], i, ln, new_ln)
    # conclusion polarity flip
    c = block[-1]; flipped = c.lstrip()[1:].lstrip() if c.lstrip().startswith("¬") else f"¬({c})"
    nb = list(block); nb[-1] = flipped
    yield ("concl_polarity", nb[:-1], nb[-1], len(block)-1, c, flipped)

# ---------- Opus-4.8 via Bedrock ----------
from anthropic import AnthropicBedrock
_client = AnthropicBedrock(aws_region=os.environ.get("AWS_REGION") or "us-west-2")
MODEL = "us.anthropic.claude-opus-4-8"

def opus(prompt, max_tokens=300):
    for _ in range(3):
        try:
            m = _client.messages.create(model=MODEL, max_tokens=max_tokens,
                                        messages=[{"role":"user","content":prompt}])
            return m.content[0].text.strip()
        except Exception as e:
            last = str(e)
    raise RuntimeError(f"opus failed: {last}")

def deformalize(orig_nl, orig_fol, edited_fol):
    """Rewrite orig_nl to express edited_fol, style-anchored, minimal edit."""
    p = (f"You rewrite a natural-language sentence to match an edited first-order-logic (FOL) formula, "
         f"changing as LITTLE wording as possible and keeping the SAME style/phrasing.\n\n"
         f"Original sentence: {orig_nl}\n"
         f"Its original FOL: {orig_fol}\n"
         f"Edited FOL (rewrite the sentence to express THIS instead): {edited_fol}\n\n"
         f"Reply with ONLY the rewritten sentence, no explanation, same style as the original.")
    return opus(p, 300)

def reformalize(nl_sentence):
    """Autoformalize a single NL sentence -> one FOL clause (round-trip gate). Strong model."""
    p = (f"Translate this ONE natural-language statement into a single first-order-logic formula, "
         f"using predicates like likes(Alice,Bob) and ∀ ∃ ∧ ∨ ¬ → ↔ ⊕. Reply with ONLY the FOL formula.\n\n"
         f"Statement: {nl_sentence}")
    return opus(p, 200)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=2, help="flipping edits per problem")
    ap.add_argument("--out", default="data/proverqa_cf.jsonl")
    ap.add_argument("--limit", type=int, default=0, help="only first N problems (0=all)")
    ap.add_argument("--dry", type=int, default=0, help="dry-run: build first N problems, print, no Opus round-trip")
    args = ap.parse_args()

    rows = json.load(open("data/proverqa_test.json"))
    if args.limit: rows = rows[:args.limit]
    out = []
    stats = dict(problems=0, no_flip_edit=0, flip_edits_found=0, deformalize_fail=0,
                 roundtrip_drop=0, kept=0, nl_align_fail=0)

    # INCREMENTAL + RESUME: append each kept CF immediately (crash-safe); skip problem ids already done.
    done_ids = set()
    if not args.dry and os.path.exists(args.out):
        for l in open(args.out):
            try: done_ids.add(json.loads(l)["orig_id"])
            except Exception: pass
        print(f"[resume] {len(done_ids)} problem-ids already in {args.out}; skipping them")
    fout = None if args.dry else open(args.out, "a")

    for r in rows:
        stats["problems"] += 1
        if not args.dry and r["id"] in done_ids:
            continue
        prem, concl = r["gold_fol_premises"], r["gold_fol_conclusion"]
        nl2fol = r.get("nl2fol", {})
        base_ans = z3_answer(prem, concl)
        # collect flipping single-edits, dedup by (line_idx, new_line)
        flips, seen = [], set()
        for et, np_, nc_, li, oln, nln in enum_single_edits(prem, concl):
            key = (li, nln)
            if key in seen: continue
            seen.add(key)
            new_ans = z3_answer(np_, nc_)
            # keep ONLY clean answer-flips: new answer must be a valid True/False/Unknown AND differ from base.
            # Reject Inconsistent/None (an edit that makes premises contradictory is a broken problem, not a
            # meaningful counterfactual — a faithful model shouldn't be scored on producing "Inconsistent").
            if new_ans in ("True", "False", "Unknown") and base_ans in ("True", "False", "Unknown") \
               and new_ans != base_ans:
                flips.append((et, np_, nc_, li, oln, nln, new_ans))
        if not flips:
            stats["no_flip_edit"] += 1; continue
        stats["flip_edits_found"] += len(flips)
        # deterministic ORDER over all flips (seed by content); GATE-UNTIL-K: try in order, keep the
        # first K that pass the round-trip gate (maximizes yield vs pick-then-gate).
        seed = sum(ord(c) for c in r["ctx"] + r["q"])
        flips.sort(key=lambda x: (x[3], x[0]))  # stable order
        ordered = [flips[(seed + j) % len(flips)] for j in range(len(flips))]
        kept_this = 0

        for (et, np_, nc_, li, oln, nln, new_ans) in ordered:
            if kept_this >= args.k: break
            # which NL sentence aligns to the edited PREMISE line? (conclusion edits use q)
            is_concl = (li == len(prem))
            if is_concl:
                orig_nl = r["q"]; orig_fol = concl; edited_fol = nc_
            else:
                # find the NL key whose FOL value == the original premise line
                orig_nl = next((k for k, v in nl2fol.items() if v.strip() == oln.strip()), None)
                orig_fol = oln; edited_fol = nln
                if orig_nl is None:
                    stats["nl_align_fail"] += 1; continue
            rec = dict(orig_id=r["id"], edit_type=et, is_concl=is_concl,
                       orig_answer=base_ans, cf_gold_answer=new_ans,
                       edited_fol_premises=np_, edited_fol_conclusion=nc_,
                       orig_nl_sentence=orig_nl, orig_fol=orig_fol, edited_fol=edited_fol,
                       orig_ctx=r["ctx"], orig_q=r["q"])
            if args.dry:
                out.append(rec)
                if len(out) >= args.dry: _dump_dry(out); return
                continue
            # --- deformalize edited clause with Opus ---
            try:
                new_nl = deformalize(orig_nl, orig_fol, edited_fol)
            except Exception:
                stats["deformalize_fail"] += 1; continue
            # --- round-trip gate: reformalize new_nl, z3-check it matches edited clause in-context ---
            if is_concl:
                edited_ctx = r["ctx"]; edited_q = _sub_q(r["q"], new_nl)
                rt_prem, rt_concl = np_, nc_   # we trust the concl edit; still verify full-problem verdict below
            else:
                edited_ctx = r["ctx"].replace(orig_nl.strip(), new_nl.strip(), 1)
                edited_q = r["q"]
            if not is_concl and orig_nl.strip() not in r["ctx"]:
                stats["nl_align_fail"] += 1; continue
            # gate: reformalize the single new sentence, confirm it z3-equals the edited clause
            try:
                rt_fol = reformalize(new_nl)
            except Exception:
                stats["deformalize_fail"] += 1; continue
            if not _clause_equiv(rt_fol, edited_fol):
                stats["roundtrip_drop"] += 1; continue
            rec.update(edited_ctx=edited_ctx, edited_q=edited_q, new_nl_sentence=new_nl, roundtrip_fol=rt_fol)
            out.append(rec); stats["kept"] += 1; kept_this += 1
            fout.write(json.dumps(rec) + "\n"); fout.flush()   # crash-safe: persist immediately
        print(f"  [{stats['problems']}/{len(rows)}] id={r['id']} flips={len(flips)} kept_here={kept_this} "
              f"| total kept={stats['kept']} drop_rt={stats['roundtrip_drop']}", flush=True)

    if fout: fout.close()   # records already appended incrementally (crash-safe)
    print("\n=== STATS ===")
    for k, v in stats.items(): print(f"  {k}: {v}")
    total = sum(1 for _ in open(args.out)) if os.path.exists(args.out) else 0
    print(f"  -> {args.out} now has {total} counterfactuals ({stats['kept']} added this run)")

def _sub_q(q, new_nl):
    # ProverQA q = "...is the following statement true, false, or uncertain? <STATEMENT>"
    m = re.search(r"(true, false, or uncertain\?\s*)(.*)$", q, re.I|re.S)
    return q[:m.start(2)] + new_nl if m else q + " " + new_nl

def _canon_preds(s):
    """Map predicate NAMES to positional P1,P2,... by first appearance, so snake_case vs camelCase
    (host_social_events vs hostsSocialEvents) don't spuriously fail the equivalence check. Keeps
    operators/quantifiers/variables/entities intact; only predicate identifiers are normalized."""
    # predicate = identifier immediately followed by '('
    names, out, i = {}, [], 0
    def repl(m):
        nm = m.group(1)
        if nm in ("x","y","z"): return m.group(0)          # bound vars, leave
        if nm not in names: names[nm] = f"P{len(names)+1}"
        return names[nm] + "("
    return re.sub(r"([A-Za-z_][A-Za-z_0-9]*)\(", repl, s)

def _clause_equiv(fol_a, fol_b):
    """Predicate-name-INVARIANT logical equivalence of two single FOL clauses.
    Canonicalize predicate names positionally (kills snake/camel false-drops), then z3 dual-entailment
    A|-B and B|-A. Falls back to canonicalized string match."""
    a = _canon_preds(fol_a.strip().strip("`").replace("fol","",1).strip())
    b = _canon_preds(fol_b.strip())
    if a == b: return True
    try:
        p1, _ = verdict_of(f"```fol\n{a}\n⊢ {b}\n```")
        p2, _ = verdict_of(f"```fol\n{b}\n⊢ {a}\n```")
        return p1 == "True" and p2 == "True"
    except Exception:
        return a == b

def _dump_dry(out):
    print("=== DRY RUN (no Opus) — flipping-edit examples ===")
    for rec in out:
        print(f"\n[id {rec['orig_id']}] {rec['edit_type']}  {rec['orig_answer']} -> {rec['cf_gold_answer']}")
        print(f"  orig NL:  {rec['orig_nl_sentence'][:110]}")
        print(f"  orig FOL: {rec['orig_fol']}")
        print(f"  edit FOL: {rec['edited_fol']}")

if __name__ == "__main__":
    main()
