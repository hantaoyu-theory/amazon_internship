"""Canonical re-score of inst2's ProofWriter skeleton+ladder jsonls (integrity gate).
Re-extract FOL from full_text, run fol_to_smt->z3 dual-solve FRESH (ignore stored pred), raw + CWA.
Peak-over-steps per (method,size). Handles skel_pw_<sz> and ladder_pw_<sz>_from_<author>."""
import argparse, json, glob, os, sys, re
sys.path.insert(0, "core")
from verify import extract_fol
from fol_to_smt import fol_to_smt
from rlvr_study import verdict

ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="/tmp/pw_inst2"); args = ap.parse_args()

def score_file(path):
    raw_ok = cwa_ok = n = 0
    for line in open(path):
        line = line.strip()
        if not line: continue
        r = json.loads(line); n += 1
        gold = r["gold_answer"]
        try:
            prem, concl = extract_fol(r["full_text"])
            if not concl: pred = None
            else:
                th, c = fol_to_smt(prem, concl); pred, _ = verdict(th, c, 5.0, tolerant=True)
        except Exception:
            pred = None
        p = str(pred)
        if p == gold: raw_ok += 1
        cwa_pred = "Unknown" if p in ("None", "Unknown", "Inconsistent", "timeout") else p
        if cwa_pred == gold: cwa_ok += 1
    return n, raw_ok, cwa_ok

def tag(f):
    b = os.path.basename(f).replace("eval_", "").replace(".jsonl", "")
    m = re.match(r"(skel|skeleton|ladder)_pw_([\d.]+b)", b)
    return (m.group(1).replace("skeleton","skel"), m.group(2)) if m else (None, None)

from collections import defaultdict
cells = defaultdict(list)
for f in sorted(glob.glob(os.path.join(args.dir, "eval_skel*_pw_*.jsonl")) + glob.glob(os.path.join(args.dir, "eval_ladder_pw_*.jsonl"))):
    meth, sz = tag(f)
    if not meth: continue
    n, raw_ok, cwa_ok = score_file(f)
    if n == 0: continue
    st = re.search(r"_s(\d+)", f); step = int(st.group(1)) if st else 0
    cells[(meth, sz)].append((round(100*raw_ok/n, 1), round(100*cwa_ok/n, 1), step))
    print(f"  {meth}_{sz}_s{step}: raw={round(100*raw_ok/n,1)} cwa={round(100*cwa_ok/n,1)} (n={n})", flush=True)

print("\n===== PEAK-OVER-STEPS (canonical, skeleton+ladder) — raw / CWA =====")
print(f"{'method':10s}" + "".join(f"{s:>16s}" for s in ["1.7b", "4b", "8b"]))
for meth in ["skel", "ladder"]:
    row = f"{meth:10s}"
    for sz in ["1.7b", "4b", "8b"]:
        v = cells.get((meth, sz), [])
        if v:
            praw = max(x[0] for x in v); pcwa = max(x[1] for x in v)
            pstep = max(v, key=lambda x: x[0])[2]
            row += f"{f'{praw}/{pcwa}(s{pstep})':>16s}"
        else: row += f"{'—':>16s}"
    print(row)
