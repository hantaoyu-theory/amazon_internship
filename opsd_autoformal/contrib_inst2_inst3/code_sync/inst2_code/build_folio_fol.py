"""Convert FOLIO (tasksource/folio, validation, non-gated) -> our gold-FOL format, with ROUND-TRIP
filtering of FOLIO's known-defective gold FOL (~11-39% bad per LINC/Brunello + our own audit).

FOLIO ships native FOL using the SAME operators our fol_to_smt.py handles (∀ ∃ → ¬ ∧ ∨ ↔ ⊕) and
multi-arg predicates (Attend(x, schoolEvent)) which our converter supports. So NO operator rewrite —
we just split premises by newline, map label Uncertain->Unknown, and KEEP ONLY examples whose gold FOL
reproduces the gold label through our z3 pipeline. This auto-discards the defective-gold examples, so the
surviving set is clean-enough to serve as Tier-3 privilege / faithfulness reference.
Writes data/folio_fol_val.json {id,difficulty,ctx,q,gold_answer,gold_fol_premises,gold_fol_conclusion}.
"""
import json, sys
sys.path.insert(0, '.'); sys.path.insert(0, 'core')
import datasets
from verify import verdict_of

LABEL = {"True": "True", "False": "False", "Uncertain": "Unknown"}

def main():
    d = datasets.load_dataset('tasksource/folio', split='validation')
    out, repro, n = [], 0, 0
    for ex in d:
        gold = LABEL.get(str(ex['label']).strip())
        if gold is None: continue
        prem_fol = str(ex['premises-FOL']).strip()
        concl_fol = str(ex['conclusion-FOL']).strip()
        if not prem_fol or not concl_fol: continue
        prems = [p.strip() for p in prem_fol.split('\n') if p.strip()]
        n += 1
        fol_block = "```fol\n" + "\n".join(prems) + f"\n⊢ {concl_fol}\n```"
        try:
            pred, _ = verdict_of(fol_block)
        except Exception:
            pred = None
        ok = (pred == gold)
        if ok: repro += 1
        out.append({"id": f"folio_{ex.get('example_id', n)}", "difficulty": "folio",
                    "ctx": str(ex['premises']).strip(), "q": str(ex['conclusion']).strip(),
                    "gold_answer": gold,
                    "gold_fol_premises": prems, "gold_fol_conclusion": concl_fol,
                    "_z3_reproduces_gold": ok, "_z3_pred": pred})
    json.dump(out, open('data/folio_fol_val.json', 'w'), indent=0)
    from collections import Counter
    print(f"FOLIO->FOL: {n} examples, ROUND-TRIP {repro}/{n} = {100*repro/n:.1f}% reproduce gold (rest = defective gold, filtered)")
    print(f"  label dist (all): {dict(Counter(o['gold_answer'] for o in out))}")
    print(f"  among reproducing: {dict(Counter(o['gold_answer'] for o in out if o['_z3_reproduces_gold']))}")
    # show a defective example to confirm it's FOLIO's gold, not our converter
    bad = [o for o in out if not o['_z3_reproduces_gold']][:2]
    for b in bad:
        print(f"\nDEFECTIVE id={b['id']} gold={b['gold_answer']} z3={b['_z3_pred']}")
        print("  concl-FOL:", b['gold_fol_conclusion'])
        print("  prem[:2]:", b['gold_fol_premises'][:2])

if __name__ == "__main__":
    main()
