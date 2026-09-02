"""Re-score ALL OPSD + base ProverQA cells with the FIXED fol_to_smt (z3) AND Vampire, peak-over-steps,
plain accuracy (ProverQA is OPEN-world — NO CWA). Emits per-cell: old-stored-acc, new-z3, new-vampire,
and the z3-vs-vampire agreement. Explicit tag→(size,glob) map — only UNAMBIGUOUS ProverQA-OPSD tags.
Committal handled separately (needs the 222-item instrument check)."""
import json, glob, os, sys, re
sys.path.insert(0, "core")
from verify import extract_fol, verdict as z3v
from fol_to_smt import fol_to_smt
from fol_to_tptp import verdict_e

def z3_pred(ft):
    try:
        p, c = extract_fol(ft)
        if not c: return "None"
        if not isinstance(p, list): p = [p] if p else []
        return str(z3v(*fol_to_smt(p, c), 5.0, tolerant=True)[0])
    except Exception: return "None"

def vamp_pred(ft):
    try:
        p, c = extract_fol(ft)
        if not c: return "None"
        if not isinstance(p, list): p = [p] if p else []
        return str(verdict_e(p, c, timeout=5.0)[0])
    except Exception: return "None"

def acc(path, scorer):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    if not rows: return None
    ok = sum(1 for r in rows if scorer(r["full_text"]) == r["gold_answer"])
    stored = sum(1 for r in rows if r.get("answer_correct"))
    return round(100*ok/len(rows), 1), round(100*stored/len(rows), 1), len(rows)

# VERIFIED tag->glob map (peak-over-steps). gold split by size (opsd_rr for 1.7/14/32; clipabl_noclip for 4/8).
CELLS = {
  "base":       {s: f"results/eval_base_{s}_g.jsonl" for s in ["1.7b","4b","8b","14b","32b"]},
  "gold":       {"1.7b":"results/eval_opsd_rr_1.7b_s*.jsonl","14b":"results/eval_opsd_rr_14b_s*.jsonl",
                 "32b":"results/eval_opsd_rr_32b_s*.jsonl","4b":"results/eval_clipabl4b_noclip_s*.jsonl",
                 "8b":"results/eval_clipabl8b_noclip_s*.jsonl"},
  "skeleton":   {s: f"results/eval_skel_{s}_*.jsonl" for s in ["1.7b","4b","8b","14b","32b"]},
  "vocab":      {"8b":"results/eval_vocab_8b_*.jsonl","14b":"results/eval_vocab_14b_*.jsonl","32b":"results/eval_vocab_32b_*.jsonl",
                 "1.7b":"inbox/inst3/eval_vocab_1.7b_s*.jsonl","4b":"inbox/inst3/eval_vocab_4b_s*.jsonl"},
  "ladder":     {s: f"results/eval_ladder_{s}_*.jsonl" for s in ["1.7b","4b","8b","14b"]},
  "ladderR":    {s: f"results/eval_ladderR_{s}_*.jsonl" for s in ["1.7b","4b","8b","14b","32b"]},
  "t1_far":     {s: f"results/eval_t1_rr_{s}_*.jsonl" for s in ["1.7b","4b","8b","14b","32b"]},
}
SIZES = ["1.7b","4b","8b","14b","32b"]

def peak(pat, scorer):  # returns (best_new, stored_at_best, step, n) or None
    files = glob.glob(pat)
    if not files: return None
    best = None
    for f in sorted(files):
        r = acc(f, scorer)
        if r and (best is None or r[0] > best[0]):
            st = re.search(r"_s(\d+)", os.path.basename(f)); best = (r[0], r[1], st.group(1) if st else "-", r[2])
    return best

print(f"{'cell':14s}{'size':6s}{'z3-new':>8s}{'vamp':>8s}{'stored-old':>11s}{'n':>5s}{'step':>6s}")
out = {}
for cell, szmap in CELLS.items():
    out[cell] = {}
    for s in SIZES:
        pat = szmap.get(s)
        if not pat: print(f"{cell:14s}{s:6s}{'—(no cell)':>8s}"); continue
        pz = peak(pat, z3_pred)
        if pz is None: print(f"{cell:14s}{s:6s}{'MISSING':>8s}  (pat={pat})"); out[cell][s]=None; continue
        # vampire only on the z3-peak file (vampire is slow): find that file
        # (re-find peak file) — reuse pat's best by z3
        bestf=None; bz=-1
        for f in sorted(glob.glob(pat)):
            r=acc(f,z3_pred)
            if r and r[0]>bz: bz=r[0]; bestf=f
        vr = acc(bestf, vamp_pred) if bestf else None
        vv = vr[0] if vr else None
        out[cell][s] = {"z3":pz[0],"vamp":vv,"stored":pz[1],"n":pz[3],"step":pz[2]}
        print(f"{cell:14s}{s:6s}{pz[0]:>8}{(vv if vv is not None else '—'):>8}{pz[1]:>11}{pz[3]:>5}{pz[2]:>6}", flush=True)
json.dump(out, open("results/opsd_rescore_fixed.json","w"), indent=2)
print("\nwrote results/opsd_rescore_fixed.json")
