#!/usr/bin/env python3
"""Vampire-score (acc + pass^4) the teacher=1.7b ProverQA cells in /tmp/vamp17/, for the
capability-free CD-vs-OPCD table on the paper's scorer (Vampire) instead of registry/z3."""
import json, glob, os, sys
from math import comb
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, "/home/ubuntu/hantaoyu/opsd_autoformal/core")
from verify import extract_fol
from fol_to_tptp import verdict_e
def one(a):
    g, ft = a; p, c = extract_fol(ft)
    if c is None: return 0
    try: v, _ = verdict_e(p, c, timeout=3); return int(str(v) == str(g))
    except Exception: return 0
def metrics(path):
    rows = [json.loads(l) for l in open(path)]
    with ProcessPoolExecutor(max_workers=48) as ex:
        vc = list(ex.map(one, [(str(r.get("gold_answer")), r.get("full_text", "")) for r in rows], chunksize=8))
    n = len(vc) // 8
    acc = 100 * sum(vc) / len(vc)
    p4 = 100 * sum(comb(sum(vc[i*8:(i+1)*8]), 4) / comb(8, 4) for i in range(n)) / n
    return round(acc, 1), round(p4, 1)
D = sys.argv[1] if len(sys.argv) > 1 else "/tmp/vamp17"
res = {}
for f in sorted(glob.glob(f"{D}/*.jsonl")):
    k = os.path.basename(f)[:-6]; res[k] = metrics(f)
    print(f"  {k:<18} acc {res[k][0]:5}  pass4 {res[k][1]:5}", flush=True)
print("\n=== Vampire-scored, teacher=1.7B ProverQA — Δ over own base ===")
cb, ob = res.get("base_sft"), res.get("base_opd")
print(f"  base:  CD {cb[0]}/{cb[1]}   OPCD {ob[0]}/{ob[1]}")
print(f"  {'priv':<9}{'CD acc/p4':>14}{'Δp4':>7}{'OPCD acc/p4':>15}{'Δp4':>7}")
for lab, priv in [("+Unpars","base_syntax"),("+XOR","base_xor"),("+fa-drop","base_fadrop"),("+fa-scope","base_fascope"),("+Coref","base_coref"),("+Gold","gold")]:
    if (priv+"_sft") not in res and (priv+"_opd") not in res: continue
    cs, os_ = res.get(priv+"_sft"), res.get(priv+"_opd")
    cd = f"{cs[0]}/{cs[1]} (Δp4 {cs[1]-cb[1]:+.1f})" if cs else "pending"
    op = f"{os_[0]}/{os_[1]} (Δp4 {os_[1]-ob[1]:+.1f})" if os_ else "pending"
    print(f"  {lab:<9} CD {cd:<26} OPCD {op}")
