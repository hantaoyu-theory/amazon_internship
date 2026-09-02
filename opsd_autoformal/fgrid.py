#!/usr/bin/env python3
"""Re-score the FOLIO-native student grid with the CORRECTED canonical parser (backtracking quantifier
bodies + constant-name sanitization now live in core/fol_to_smt.py). For each cell: score all 8
checkpoints, re-pick peak by full-203 Vampire acc, then report full-203 AND clean-gold-subset metrics.
Clean-gold subset = problems where the gold FOL round-trips to its own label (label ceiling 100%).
  FOL_PROVER=./bin/vampire python3 fgrid.py
"""
import json, sys, glob, re, collections
from concurrent.futures import ProcessPoolExecutor
from math import comb
sys.path.insert(0, "core")
from verify import extract_fol
from fol_to_tptp import verdict_e
S = 8
def one(row):
    g = str(row.get("gold_answer")); prem, concl = extract_fol(row.get("full_text", ""))
    if concl is None: return 0
    try: v, _ = verdict_e(prem, concl, timeout=3); return int(str(v) == g)
    except Exception: return 0
def metrics(vc, mask):
    n = len(vc) // S
    idx = [i for i in range(n) if (mask is None or mask[i])]
    if not idx: return (0.0, 0.0, 0)
    acc = 100 * sum(vc[i*S+j] for i in idx for j in range(S)) / (len(idx)*S)
    p4 = 100 * sum(comb(sum(vc[i*S:(i+1)*S]), 4)/comb(S, 4) for i in idx) / len(idx)
    return (acc, p4, len(idx))
if __name__ == "__main__":
    folio = json.load(open("data/folio_test.json"))
    gold = [str(r["gold_answer"]) for r in folio]
    gv = json.load(open("/tmp/verds_fix2.json"))["FOLIO"]        # gold verdicts under corrected parser
    mask = [gv[i] == gold[i] for i in range(len(gold))]          # clean-gold subset
    print(f"clean-gold subset (gold FOL round-trips to label): {sum(mask)}/{len(mask)}\n", flush=True)
    files = collections.defaultdict(dict)
    for fn in glob.glob("/opt/dlami/nvme/fgrid/*.jsonl"):
        m = re.match(r'.*/(base|gold|vocab)_(sft|opd)_(\d+\.?\d*b)_s(\d+)\.jsonl', fn)
        if m: files[(m.group(3), f"{m.group(1)}_{m.group(2)}")][int(m.group(4))] = fn
    out = {}
    order = {"1.7b": 0, "4b": 1, "8b": 2}
    with ProcessPoolExecutor(max_workers=96) as ex:
        # untrained base row (teacher-independent), if present
        bf = "results/eval_base17_folio_bare8192.jsonl"
        try:
            rows = [json.loads(l) for l in open(bf)]
            vc = list(ex.map(one, rows, chunksize=4))
            af, ap, _ = metrics(vc, None); asb, apb, ns = metrics(vc, mask)
            out["base(no-distill)"] = {"peak": None, "acc_full": round(af,1), "p4_full": round(ap,1), "acc_sub": round(asb,1), "p4_sub": round(apb,1)}
            print(f"{'base(no-distill)':<22} full203 {af:.1f}/{ap:.1f}   clean{ns} {asb:.1f}/{apb:.1f}", flush=True)
        except Exception as e:
            print("base row skipped:", e, flush=True)
        for (T, PM) in sorted(files, key=lambda k: (order.get(k[0], 9), k[1])):
            steps = files[(T, PM)]
            best = None
            for st, fn in sorted(steps.items()):
                rows = [json.loads(l) for l in open(fn)]
                if len(rows) % S: continue
                vc = list(ex.map(one, rows, chunksize=4))
                af = metrics(vc, None)
                if best is None or af[0] > best[1]:
                    best = (st, af[0], af[1], vc)
            if best is None: continue
            st, accf, p4f, vc = best
            accs, p4s, ns = metrics(vc, mask)
            out[f"{T} {PM}"] = {"peak": st, "acc_full": round(accf,1), "p4_full": round(p4f,1), "acc_sub": round(accs,1), "p4_sub": round(p4s,1)}
            print(f"{T+' '+PM:<22} peak s{st:<4} full203 {accf:.1f}/{p4f:.1f}   clean{ns} {accs:.1f}/{p4s:.1f}", flush=True)
    json.dump(out, open("/opt/dlami/nvme/fgrid/results.json", "w"), indent=1)
    print("\nDONE -> /opt/dlami/nvme/fgrid/results.json", flush=True)
