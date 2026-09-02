"""Canonical re-score of ProverQA TEST eval jsonls (integrity gate for the soft-SFT row).
For each eval_<tag>.jsonl matching --glob: re-extract FOL from full_text, run fol_to_smt->z3
dual-solve FRESH (IGNORE stored pred/answer_correct), score verdict==gold_answer over the FIXED
300-item test set. Prints canonical vs stored delta so we confirm the stored numbers survive fresh z3.
Usage: python rescore_pq_test_canonical.py --glob 'results/eval_softsft_pq_1.7b_s*.jsonl'"""
import argparse, json, glob, os, sys, re
sys.path.insert(0, "core")
from verify import extract_fol, verdict as z3verdict
from fol_to_smt import fol_to_smt

ap = argparse.ArgumentParser()
ap.add_argument("--glob", required=True, help="glob of eval_*.jsonl test files to re-score")
ap.add_argument("--ds", default="data/proverqa_test.json")
ap.add_argument("--timeout", type=float, default=5.0)
args = ap.parse_args()

# NOTE: ProverQA test ids are NOT unique (1200 records share ~495 ids). eval.py scores PER-LINE over
# all rows (n=len(items)=300), so we do too — score each output line against its OWN stored gold_answer.
# (Keying a dict by id would collapse duplicates to ~239 and change the denominator vs the base/OPSD rows.)
print(f"[rescore] test set {args.ds}: {len(json.load(open(args.ds)))} problems (scoring per-line)", flush=True)

def canon_verdict(full_text):
    try:
        prem, concl = extract_fol(full_text)
        if not concl: return "None"
        th, c = fol_to_smt(prem, concl)
        v, _ = z3verdict(th, c, args.timeout, tolerant=True)
        return str(v)
    except Exception:
        return "None"

def score(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]   # per-line, all 300 (matches eval.py)
    canon_ok = stored_ok = 0
    for r in rows:
        if canon_verdict(r["full_text"]) == r["gold_answer"]: canon_ok += 1
        if r.get("answer_correct"): stored_ok += 1
    n = len(rows)
    return round(100*canon_ok/n, 1), round(100*stored_ok/n, 1), n

def tag(f): return os.path.basename(f).replace("eval_", "").replace(".jsonl", "")

files = sorted(glob.glob(args.glob), key=lambda f: int(re.search(r"_s(\d+)\.jsonl", f).group(1)) if re.search(r"_s(\d+)\.jsonl", f) else 0)
print(f"{'tag':28s} {'canon':>7s} {'stored':>7s} {'Δ':>7s} {'n':>5s}")
best = (None, -1.0)
for f in files:
    canon, stored, n = score(f)
    d = round(canon - stored, 1)
    flag = "✓" if abs(d) < 0.05 else ("~" if abs(d) <= 1.0 else "✗")
    print(f"{tag(f):28s} {canon:7.1f} {stored:7.1f} {d:+7.1f} {n:5d} {flag}", flush=True)
    if canon > best[1]: best = (tag(f), canon)
print(f"\nPEAK: {best[0]} = {best[1]:.1f} (canonical)")
