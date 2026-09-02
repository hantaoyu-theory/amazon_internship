#!/usr/bin/env python3
"""Open-world vampire pass^4 for one rollout jsonl (ProverQA/ProofWriter OOD targets: NO CWA remap).
  FOL_PROVER=./bin/vampire python3 ow_p4.py <rollout.jsonl>
correct = (prover verdict == gold_answer), Unknown stays Unknown. Groups by row 'id'."""
import json, sys, os, collections
from math import comb
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "core"))
from verify import extract_fol
from fol_to_tptp import verdict_e
def one(row):
    prem, concl = extract_fol(row.get("full_text", ""))
    if concl is None: v = None
    else:
        try: v, _ = verdict_e(prem, concl, timeout=3)
        except Exception: v = None
    return (row.get("id"), int(str(v) == str(row.get("gold_answer"))))
if __name__ == "__main__":
    rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
    with ProcessPoolExecutor(max_workers=int(os.environ.get("W", 64))) as ex:
        res = list(ex.map(one, rows, chunksize=8))
    byid = collections.defaultdict(list)
    for i, c in res: byid[i].append(c)
    allc = [c for v in byid.values() for c in v]
    avg = sum(allc)/len(allc)*100
    p4 = [comb(sum(v),4)/comb(len(v),4) for v in byid.values() if len(v) >= 4]
    print(f"avg8={avg:.1f} pass4={sum(p4)/len(p4)*100:.1f}")
