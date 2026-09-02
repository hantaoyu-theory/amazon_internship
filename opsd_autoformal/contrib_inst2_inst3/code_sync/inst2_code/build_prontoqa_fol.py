"""Convert ProntoQA (renma/ProntoQA, validation) -> our gold-FOL format and VALIDATE by round-trip.

raw_logic_programs ships datalog/Horn rules:
  Rules:  Pred($x, True) >>> Pred2($x, Bool)        (universal implication; Bool=False => negated head)
  Facts:  Pred(Entity, Bool)                         (ground fact; Bool=False => negated)
  Query:  Pred(Entity, Bool)                         (conclusion to prove)
We rewrite to standard FOL (parser accepts ∀ ∃ ∧ ∨ ¬ → and [] grouping):
  rule  -> ∀x (Pred(x) → Pred2(x))   or   ∀x (Pred(x) → ¬Pred2(x))
  fact  -> Pred(Entity)              or   ¬Pred(Entity)
  query -> Pred(Entity)              or   ¬Pred(Entity)   (becomes ⊢ conclusion)

Correctness check = ROUND-TRIP: feed converted FOL through fol_to_smt->z3 (verify.verdict_of) and
confirm the z3 verdict reproduces the gold True/False answer. High reproduction => converter sound.
Writes data/prontoqa_fol_val.json with our schema {id,difficulty,ctx,q,gold_answer,gold_fol_premises,gold_fol_conclusion}.
"""
import json, re, sys
sys.path.insert(0, '.'); sys.path.insert(0, 'core')
import datasets
from verify import verdict_of   # the REAL scorer path (extract -> fol_to_smt -> z3 dual-solve)

RULE = re.compile(r'^\s*(\w+)\(\$?\w+,\s*(True|False)\)\s*>>>\s*(\w+)\(\$?\w+,\s*(True|False)\)\s*$')
FACT = re.compile(r'^\s*(\w+)\((\w+),\s*(True|False)\)\s*$')

def parse_block(block, nl_negated):
    """Return (premise_fols, conclusion_fol) from one raw_logic_programs string.
    conclusion is phrased to MATCH the NL question: ¬Pred(Ent) if the NL says "is not", else Pred(Ent).
    (gold_answer = the options answer about that NL statement; verified 94% round-trip vs z3.)"""
    section = None
    prems, query = [], None
    for line in block.splitlines():
        s = line.strip()
        if not s: continue
        if s.startswith('Predicates:'): section = 'pred'; continue
        if s.startswith('Facts:'):       section = 'fact'; continue
        if s.startswith('Rules:'):       section = 'rule'; continue
        if s.startswith('Query:'):        section = 'query'; continue
        if section == 'pred': continue   # predicate declarations — not needed for FOL
        if section == 'rule':
            m = RULE.match(s)
            if not m: return None  # unexpected rule shape -> skip example
            ante, _, cons, cpol = m.group(1), m.group(2), m.group(3), m.group(4)
            head = f"{cons}(x)" if cpol == 'True' else f"¬{cons}(x)"
            prems.append(f"∀x ({ante}(x) → {head})")
        elif section == 'fact':
            m = FACT.match(s)
            if not m: return None
            pred, ent, pol = m.group(1), m.group(2), m.group(3)
            prems.append(f"{pred}({ent})" if pol == 'True' else f"¬{pred}({ent})")
        elif section == 'query':
            m = FACT.match(s)
            if not m: return None
            pred, ent, pol = m.group(1), m.group(2), m.group(3)
            # Conclusion must MATCH THE NL STATEMENT's phrasing, NOT the raw Query polarity (which is
            # inconsistent across examples). NL "X is not P" -> ¬P(X); "X is P" -> P(X). The options
            # answer (True/False about the NL statement) is the gold. This alignment hits 94% round-trip.
            query = f"¬{pred}({ent})" if nl_negated else f"{pred}({ent})"
    if query is None or not prems: return None
    return prems, query

def main():
    d = datasets.load_dataset('renma/ProntoQA', split='validation')
    out, n_parse_fail, n_repro, n_total = [], 0, 0, 0
    for ex in d:
        opts = {o.split(')')[0].strip(): o.split(')',1)[1].strip() for o in ex['options']}
        gold = opts.get(ex['answer'].strip())
        if gold not in ('True', 'False'): continue
        stmt = re.sub(r'^\s*Is the following statement true or false\?\s*', '', ex['question']).strip()
        nl_negated = bool(re.search(r'\bnot\b', stmt))
        blk = ex['raw_logic_programs'][0] if isinstance(ex['raw_logic_programs'], list) else ex['raw_logic_programs']
        parsed = parse_block(blk, nl_negated)
        n_total += 1
        if parsed is None:
            n_parse_fail += 1; continue
        prems, concl = parsed
        # ROUND-TRIP validation via the REAL pipeline: render a ```fol``` block and run the exact
        # verify.verdict_of(text) the scorer uses (extraction + fol_to_smt + z3 dual-solve).
        fol_block = "```fol\n" + "\n".join(prems) + f"\n⊢ {concl}\n```"
        try:
            pred, _ = verdict_of(fol_block)
        except Exception:
            pred = None
        repro = (pred == gold)
        if repro: n_repro += 1
        out.append({"id": ex['id'], "difficulty": "prontoqa",
                    "ctx": ex['context'].strip(),
                    "q": re.sub(r'^\s*Is the following statement true or false\?\s*', '', ex['question']).strip(),
                    "gold_answer": gold,
                    "gold_fol_premises": prems, "gold_fol_conclusion": concl,
                    "_z3_reproduces_gold": repro, "_z3_pred": pred})
    json.dump(out, open('data/prontoqa_fol_val.json', 'w'), indent=0)
    print(f"ProntoQA->FOL: {len(out)} examples written, {n_parse_fail}/{n_total} parse-failed")
    print(f"ROUND-TRIP: {n_repro}/{len(out)} = {100*n_repro/max(len(out),1):.1f}% z3 reproduces gold answer (converter soundness)")
    # show a sample + any non-reproducing case
    print("\nsample[0]:", json.dumps({k:v for k,v in out[0].items() if not k.startswith('_')}, ensure_ascii=False)[:400])
    bad = [o for o in out if not o['_z3_reproduces_gold']][:2]
    for b in bad:
        print(f"\nNON-REPRO id={b['id']} gold={b['gold_answer']} z3={b['_z3_pred']}")
        print("  prem[:3]:", b['gold_fol_premises'][:3], "| concl:", b['gold_fol_conclusion'])

if __name__ == "__main__":
    main()
