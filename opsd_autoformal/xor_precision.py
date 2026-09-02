#!/usr/bin/env python3
"""Positional match (rollout problem i = test[i], 8 samples/block). ProverQA is 89% XOR,
so the clean discriminator is the FALSE-POSITIVE spray: ⊕ emitted on the 34 non-XOR
problems (gold has NO ⊕ there) is unambiguously wrong. CD(spray) should be high, OPCD(targeted) low."""
import json, os, sys
from math import comb
sys.path.insert(0, "/home/ubuntu/hantaoyu/opsd_autoformal/core")
from verify import extract_fol
XG = ("⊕", "⊻")
test = json.load(open("data/proverqa_test.json"))
def is_xor(p):
    fields = list(p.get("gold_fol_premises", []) or [])
    fields.append(str(p.get("gold_fol_conclusion", "")))
    fields += [str(v) for v in (p.get("nl2fol", {}) or {}).values()]
    return any(any(g in str(f) for g in XG) for f in fields)
XLAB = [is_xor(p) for p in test]
print(f"ProverQA XOR problems: {sum(XLAB)}/{len(test)}  (non-XOR: {len(test)-sum(XLAB)})\n")

def emits(r):
    p, c = extract_fol(r.get("full_text", ""))
    fol = (str(p) if p is not None else "") + "\n" + (str(c) if c is not None else "")
    return any(g in fol for g in XG)

CELLS = [("base      / CD  ", "eval_iclr_pw_base_sft_4b_pq.jsonl"),
         ("base_xor  / CD  ", "eval_iclr_pw_base_xor_sft_4b_pq.jsonl"),
         ("base      / OPCD", "eval_iclr_pw_base_opd_4b_pq.jsonl"),
         ("base_xor  / OPCD", "eval_iclr_pw_base_xor_opd_4b_pq.jsonl")]
D = "results/iclr_pw"
print(f"{'cell':<18}{'acc':>6}{'pass4':>7}{'⊕|XOR%':>8}{'⊕|nonXOR%':>11}{'acc XOR':>9}{'acc non':>9}")
for name, fn in CELLS:
    rows = [json.loads(l) for l in open(os.path.join(D, fn))]
    em = [emits(r) for r in rows]
    ac = [int(r.get("answer_correct") or 0) for r in rows]
    isx = [XLAB[i // 8] for i in range(len(rows))]
    on  = [i for i in range(len(rows)) if isx[i]]
    off = [i for i in range(len(rows)) if not isx[i]]
    e_on  = 100 * sum(em[i] for i in on) / len(on)
    e_off = 100 * sum(em[i] for i in off) / len(off)
    a_on  = 100 * sum(ac[i] for i in on) / len(on)
    a_off = 100 * sum(ac[i] for i in off) / len(off)
    acc   = 100 * sum(ac) / len(ac)
    nb    = len(rows) // 8
    p4    = 100 * sum(comb(sum(ac[i*8:(i+1)*8]), 4) / comb(8, 4) for i in range(nb)) / nb
    print(f"{name:<18}{acc:>6.1f}{p4:>7.1f}{e_on:>7.1f}{e_off:>10.1f}{a_on:>9.1f}{a_off:>9.1f}")
print("\n⊕|nonXOR = ⊕ emitted where gold has NONE (pure false positive). CD-spray high, OPCD low = discriminative.")
print("precis   = of all ⊕-emissions, % landing on a real XOR problem (baseline ~89% by prevalence).")
