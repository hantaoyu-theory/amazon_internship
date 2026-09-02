#!/usr/bin/env python3
"""Positional Vampire pass^4 + avg@8 for a rollout jsonl.
Groups by CONSECUTIVE blocks of 8 rows (problem-major), matching eval.py / score_pq2pronto_cwa.py.
This avoids the ProverQA non-unique-`id` bug that group-by-id scorers hit.
  MODE=ow|cwa  FOL_PROVER=./bin/vampire python3 pos_p4.py <rollout.jsonl>
ow  = open-world (Unknown stays Unknown); for ProverQA/ProofWriter targets.
cwa = closed-world (not-provable => False); for ProntoQA targets.
"""
import json, sys, os
from math import comb
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "core"))
sys.path.insert(0, ".")
from verify import extract_fol
from fol_to_tptp import verdict_e

MODE = os.environ.get("MODE", "ow")

def one(row):
    prem, concl = extract_fol(row.get("full_text", "") or "")
    if concl is None:
        v = None
    else:
        try:
            v, _ = verdict_e(prem, concl, timeout=3)
        except Exception:
            v = None
    sv = str(v)
    if MODE == "cwa":
        pred = sv if sv in ("True", "False") else "False"
    else:
        pred = sv
    return int(pred == str(row.get("gold_answer")))

if __name__ == "__main__":
    rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
    with ProcessPoolExecutor(max_workers=int(os.environ.get("W", 64))) as ex:
        c = list(ex.map(one, rows, chunksize=8))
    assert len(rows) % 8 == 0, f"n_rows={len(rows)} not divisible by 8"
    avg = sum(c) / len(c) * 100
    p4s = []
    for i in range(0, len(c), 8):
        blk = c[i:i+8]
        p4s.append(comb(sum(blk), 4) / comb(len(blk), 4))
    p4 = sum(p4s) / len(p4s) * 100
    print(f"MODE={MODE} avg8={avg:.1f} pass4={p4:.1f} (n_problems={len(p4s)}, n_rows={len(rows)})")
