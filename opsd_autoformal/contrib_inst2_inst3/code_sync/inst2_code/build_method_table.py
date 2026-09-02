"""Canonical z3 re-score of the full method x size table (Qwen3 ProverQA test, n=300 per-line).
For each (method,size) it globs the step-sweep eval files, re-scores each FRESH from full_text
(ignore stored), and reports the PEAK canonical z3-accuracy + which step. base = single file."""
import json, glob, os, sys, re
sys.path.insert(0, "core")
from verify import extract_fol, verdict as z3verdict
from fol_to_smt import fol_to_smt

SIZES = ["1.7b", "4b", "8b", "14b", "32b"]

# method -> function(size) -> glob pattern (None if that cell doesn't exist)
def g(pat): return f"results/{pat}"
METHODS = {
    "base":        lambda s: g(f"eval_base_{s}_g.jsonl"),
    "hard-SFT":    lambda s: g(f"eval_sft_{s}_*.jsonl"),
    "soft-SFT":    lambda s: g(f"eval_softsft_pq_{s}_s*.jsonl"),
    "OPSD-gold":   lambda s: g(f"eval_opsd_rr_{s}_s*.jsonl") if s in ("1.7b","14b","32b") else g(f"eval_pqa_opsd_{s}_s*.jsonl"),
    "OPSD-skel":   lambda s: g(f"eval_skel_{s}_*.jsonl"),
    "OPSD-ladder": lambda s: g(f"eval_ladder_{s}_*.jsonl"),
}

def canon_verdict(ft):
    try:
        prem, concl = extract_fol(ft)
        if not concl: return "None"
        th, c = fol_to_smt(prem, concl)
        v, _ = z3verdict(th, c, 5.0, tolerant=True)
        return str(v)
    except Exception:
        return "None"

def score_file(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    if not rows: return None
    ok = sum(1 for r in rows if canon_verdict(r["full_text"]) == r["gold_answer"])
    return round(100*ok/len(rows), 1), len(rows)

def peak(pattern):
    files = glob.glob(pattern)
    if not files: return None
    best = (-1.0, None, 0)
    for f in sorted(files):
        r = score_file(f)
        if r and r[0] > best[0]:
            st = re.search(r"_s(\d+)", os.path.basename(f))
            best = (r[0], st.group(1) if st else "-", r[1])
    return best  # (acc, step, n)

table = {}
for m, fn in METHODS.items():
    row = {}
    for s in SIZES:
        pat = fn(s)
        res = peak(pat) if pat else None
        row[s] = res
        tag = "MISSING" if res is None else f"{res[0]} (s{res[1]}, n={res[2]})"
        print(f"{m:14s} {s:5s} {tag}", flush=True)
    table[m] = row

print("\n\n===== CANONICAL z3-ACCURACY (peak) — Qwen3 ProverQA test =====")
print(f"{'method':14s}" + "".join(f"{s:>9s}" for s in SIZES))
for m in METHODS:
    cells = []
    for s in SIZES:
        r = table[m][s]
        cells.append(f"{r[0]:>9.1f}" if r else f"{'—':>9s}")
    print(f"{m:14s}" + "".join(cells))
json.dump({m:{s:(table[m][s][0] if table[m][s] else None) for s in SIZES} for m in METHODS},
          open("results/method_table_canonical.json","w"), indent=2)
print("\nwrote results/method_table_canonical.json")
