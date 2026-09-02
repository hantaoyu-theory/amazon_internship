#!/usr/bin/env python3
"""Vampire-CWA score one ProntoQA rollout jsonl: avg@8 + pass^4 with not-provable=>False.
  FOL_PROVER=./bin/vampire python3 cwa_p4.py <rollout.jsonl>
Groups by row 'id' (8 samples/problem). Matches score_pronto_cwa.py's CWA rule."""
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
    sv = str(v); cwa = sv if sv in ("True", "False") else "False"
    return (row.get("id"), int(cwa == str(row.get("gold_answer"))))
if __name__ == "__main__":
    path = sys.argv[1]
    rows = [json.loads(l) for l in open(path) if l.strip()]
    with ProcessPoolExecutor(max_workers=int(os.environ.get("W", 64))) as ex:
        res = list(ex.map(one, rows, chunksize=8))
    byid = collections.defaultdict(list)
    for i, c in res: byid[i].append(c)
    allc = [c for v in byid.values() for c in v]
    avg = sum(allc) / len(allc) * 100
    p4 = [comb(sum(v), 4) / comb(len(v), 4) for v in byid.values() if len(v) >= 4]
    pass4 = sum(p4) / len(p4) * 100
    print(f"CWA avg@8={avg:.1f} pass4={pass4:.1f} (n_problems={len(byid)}, n_rollouts={len(rows)})")
