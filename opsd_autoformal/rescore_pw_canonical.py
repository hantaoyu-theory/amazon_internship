"""Canonical re-score of inst2's ProofWriter eval jsonls (integrity gate: never promote helper numbers
without re-scoring with inst1's canonical scorer). For each jsonl: re-extract FOL from full_text via
verify.extract_fol, run fol_to_smt->z3 dual-solve FRESH (don't trust stored 'pred'), score vs gold_answer.
Reports BOTH raw open-world AND CWA (closed-world: z3 Unknown/None on a CWA dataset -> treat as the
not-provable class, i.e. match gold if gold is Unknown). Prints peak-over-steps per method/size.
Usage: python rescore_pw_canonical.py --dir /tmp/pw_inst2"""
import argparse, json, glob, os, sys, re
sys.path.insert(0, "core")
from verify import extract_fol
from fol_to_smt import fol_to_smt
from rlvr_study import verdict

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="/tmp/pw_inst2")
args = ap.parse_args()

def score_file(path):
    raw_ok = cwa_ok = n = 0
    for line in open(path):
        line = line.strip()
        if not line: continue
        r = json.loads(line); n += 1
        gold = r["gold_answer"]
        # re-extract + re-solve FRESH from full_text (canonical, ignore stored pred)
        try:
            prem, concl = extract_fol(r["full_text"])
            if not concl:
                pred = None
            else:
                th, c = fol_to_smt(prem, concl)
                pred, _ = verdict(th, c, 5.0, tolerant=True)
        except Exception:
            pred = None
        p = str(pred)
        # raw open-world: exact match
        if p == gold: raw_ok += 1
        # CWA: ProofWriter Unknown = not-derivable. Open-world z3 'Unknown'/None/timeout on a
        # closed-world theory maps to the Unknown class; True/False stay as-is.
        cwa_pred = "Unknown" if p in ("None", "Unknown", "Inconsistent", "timeout") else p
        if cwa_pred == gold: cwa_ok += 1
    return n, raw_ok, cwa_ok

# group files by (method,size), find peak-over-steps for each
files = glob.glob(os.path.join(args.dir, "eval_*.jsonl"))
def tag(f):
    b = os.path.basename(f).replace("eval_", "").replace(".jsonl", "")
    m = re.match(r"(base|sft|dpo|opsd)_pw_([\d.]+b)", b)
    return (m.group(1), m.group(2)) if m else (None, None)

from collections import defaultdict
cells = defaultdict(list)   # (method,size) -> list of (raw_acc, cwa_acc, step, n)
for f in sorted(files):
    meth, sz = tag(f)
    if not meth: continue
    n, raw_ok, cwa_ok = score_file(f)
    if n == 0: continue
    st = re.search(r"_s(\d+)", f); step = int(st.group(1)) if st else 0
    cells[(meth, sz)].append((round(100*raw_ok/n, 1), round(100*cwa_ok/n, 1), step, n))
    print(f"  {meth}_{sz}_s{step}: raw={round(100*raw_ok/n,1)} cwa={round(100*cwa_ok/n,1)} (n={n})", flush=True)

print("\n===== PEAK-OVER-STEPS (canonical re-score) =====")
print(f"{'method':10s}" + "".join(f"{s:>16s}" for s in ["1.7b", "4b", "8b"]))
for meth in ["base", "sft", "dpo", "opsd"]:
    row = f"{meth:10s}"
    for sz in ["1.7b", "4b", "8b"]:
        vals = cells.get((meth, sz), [])
        if vals:
            praw = max(v[0] for v in vals); pcwa = max(v[1] for v in vals)
            row += f"{f'{praw}/{pcwa}':>16s}"
        else:
            row += f"{'—':>16s}"
    print(row)
print("(raw open-world / CWA)")
