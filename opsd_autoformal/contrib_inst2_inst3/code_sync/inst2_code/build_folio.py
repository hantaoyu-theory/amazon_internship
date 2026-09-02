"""Build FOLIO (tasksource/folio, 1001 train / 203 val, WITH gold premises-FOL + conclusion-FOL) to our
schema. Harder + non-saturating vs ProofWriter; expert-written gold FOL drives skeleton/vocab/gold privileges.
Scored on the HUMAN label (True/False/Unknown), not the gold-FOL's z3 verdict (FOLIO gold FOL is ~40% noisy),
so noisy gold FOL only affects privilege CONTENT, not the scoring target. Eval via Vampire (equality-capable)."""
import json, re
from datasets import load_dataset

def lab(x): return {"True":"True","False":"False","Uncertain":"Unknown"}.get(x, x)

def conv(split):
    ds = load_dataset("tasksource/folio")[split]
    out=[]
    for r in ds:
        if not r.get("premises-FOL") or not r.get("conclusion-FOL"): continue
        prem = [p.strip() for p in r["premises"].split("\n") if p.strip()]
        premfol = [p.strip() for p in r["premises-FOL"].split("\n") if p.strip()]
        out.append({
            "id": f"folio-{split}-{r['example_id']}",
            "difficulty": "folio",
            "ctx": r["premises"].strip(),
            "q": r["conclusion"].strip(),
            "gold_answer": lab(r["label"]),
            "gold_fol_premises": premfol,
            "gold_fol_conclusion": r["conclusion-FOL"].strip(),
        })
    return out

if __name__=="__main__":
    import collections
    tr=conv("train"); va=conv("validation")
    json.dump(tr, open("data/folio_train.json","w"), indent=0)
    json.dump(va, open("data/folio_test.json","w"), indent=0)
    for nm,d in [("train",tr),("test",va)]:
        print(f"folio_{nm}: {len(d)} | gold {dict(collections.Counter(x['gold_answer'] for x in d))}")
