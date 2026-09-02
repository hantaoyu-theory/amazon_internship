#!/usr/bin/env python3
"""XOR-hint OOD-transfer smoking gun: does the XOR rule (⊕) transfer from PW-training
(⊕-free) to XOR-real OOD sets? Measure ⊕-emission rate + acc + pass4 per cell.
Compares base_xor vs base, CD vs OPCD. Also teacher-trace ⊕-rate (was there anything to imitate?)."""
import json, os, sys
from math import comb
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, "/home/ubuntu/hantaoyu/opsd_autoformal/core")
from verify import extract_fol
from fol_to_tptp import verdict_e

XOR_GLYPHS = ("⊕", "⊻")  # ⊕ (the taught symbol) and ⊻ (alt xor)
D = "results/iclr_pw"

def prep(r):
    """-> (gold, premises, conclusion, has_xor_in_FOL)"""
    p, c = extract_fol(r.get("full_text", ""))
    folstr = (str(p) if p is not None else "") + "\n" + (str(c) if c is not None else "")
    return str(r.get("gold_answer")), p, c, any(g in folstr for g in XOR_GLYPHS)

def score(args):
    g, p, c = args
    if c is None:
        return 0            # unparseable -> wrong
    try:
        v, _ = verdict_e(p, c, timeout=3)
        return int(str(v) == g)
    except Exception:
        return 0

def analyze(fn, S=8):
    path = os.path.join(D, fn)
    if not os.path.exists(path):
        return None
    rows = [json.loads(l) for l in open(path)]
    pre = [prep(r) for r in rows]
    xor = [x[3] for x in pre]
    with ProcessPoolExecutor(max_workers=48) as ex:
        vc = list(ex.map(score, [(g, p, c) for g, p, c, _ in pre], chunksize=8))
    n = len(rows) // S
    acc = 100 * sum(vc) / len(vc)
    p4 = 100 * sum(comb(sum(vc[i*S:(i+1)*S]), 4) / comb(S, 4) for i in range(n)) / n
    xrate = 100 * sum(xor) / len(xor)
    # accuracy conditioned on whether this rollout emitted ⊕
    xi = [i for i, b in enumerate(xor) if b]
    ni = [i for i, b in enumerate(xor) if not b]
    acc_x = 100 * sum(vc[i] for i in xi) / len(xi) if xi else float("nan")
    acc_n = 100 * sum(vc[i] for i in ni) / len(ni) if ni else float("nan")
    # fraction of PROBLEMS with >=1 ⊕ sample
    prob_x = 100 * sum(1 for i in range(n) if any(xor[i*S:(i+1)*S])) / n
    return dict(N=n, xrate=xrate, acc=acc, p4=p4, acc_x=acc_x, acc_n=acc_n, prob_x=prob_x, nx=len(xi))

CELLS = [
    ("base      / CD  ", "eval_iclr_pw_base_sft_4b_pq.jsonl"),
    ("base_xor  / CD  ", "eval_iclr_pw_base_xor_sft_4b_pq.jsonl"),
    ("base      / OPCD", "eval_iclr_pw_base_opd_4b_pq.jsonl"),
    ("base_xor  / OPCD", "eval_iclr_pw_base_xor_opd_4b_pq.jsonl"),
]
print("=== ProverQA OOD (XOR is real & prevalent here); PW-trained, teacher=4B ===")
print(f"{'cell':<18}{'N':>4}{'⊕/roll%':>9}{'⊕/prob%':>9}{'acc%':>7}{'pass4%':>8}{'acc|⊕':>7}{'acc|no⊕':>8}{'#⊕roll':>8}")
R = {}
for name, fn in CELLS:
    r = analyze(fn)
    R[name.strip()] = r
    if r is None:
        print(f"{name:<18}  (missing)")
        continue
    print(f"{name:<18}{r['N']:>4}{r['xrate']:>9.2f}{r['prob_x']:>9.1f}{r['acc']:>7.1f}{r['p4']:>8.1f}"
          f"{r['acc_x']:>7.1f}{r['acc_n']:>8.1f}{r['nx']:>8}")

def dlt(a, b, k):
    if R.get(a) and R.get(b):
        return R[a][k] - R[b][k]
    return float("nan")
print("\n=== Δ-from-XOR-hint (base_xor − base) on ProverQA OOD ===")
print(f"  CD  : ⊕/roll {dlt('base_xor  / CD','base      / CD','xrate'):+.2f}pp   "
      f"acc {dlt('base_xor  / CD','base      / CD','acc'):+.1f}   pass4 {dlt('base_xor  / CD','base      / CD','p4'):+.1f}")
print(f"  OPCD: ⊕/roll {dlt('base_xor  / OPCD','base      / OPCD','xrate'):+.2f}pp   "
      f"acc {dlt('base_xor  / OPCD','base      / OPCD','acc'):+.1f}   pass4 {dlt('base_xor  / OPCD','base      / OPCD','p4'):+.1f}")

# teacher trace: was there any ⊕ for CD to imitate on PW?
tt = "results/iclr_pw/teach_4b_base_xor.jsonl"
if os.path.exists(tt):
    rows = [json.loads(l) for l in open(tt)]
    xr = sum(prep(r)[3] for r in rows)
    print(f"\n=== teacher(4B)+XOR trace on PW (what CD imitates): "
          f"⊕ in {xr}/{len(rows)} = {100*xr/len(rows):.2f}%  (PW is ⊕-free -> expect ~0) ===")
