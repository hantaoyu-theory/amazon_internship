"""Canonical re-score of inst2's ProverQA-CF eval jsonls (integrity gate).
For each eval_cf_*.jsonl: re-extract FOL from full_text, run fol_to_smt->z3 dual-solve FRESH
(IGNORE stored pred/answer_correct), score verdict==cf gold_answer. Report CF-acc(222) and
committal(92) over the FIXED, model-independent subsets defined purely by the CF dataset.
Prints a canonical vs stored delta so we can confirm inst2's numbers survive fresh z3.
Usage: python rescore_cf_canonical.py --dir /tmp/cf_inst2"""
import argparse, json, glob, os, sys, re
sys.path.insert(0, "core")
from verify import extract_fol
from fol_to_smt import fol_to_smt
from verify import verdict as z3verdict

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="/tmp/cf_inst2")
ap.add_argument("--ds", default="/tmp/cf_inst2/proverqa_cf_eval.json")
args = ap.parse_args()

cfset = {x["id"]: x for x in json.load(open(args.ds))}
committal = {i for i, x in cfset.items() if x["gold_answer"] != "Unknown"}   # fixed 92
assert len(cfset) == 222 and len(committal) == 92, f"dataset shape wrong: {len(cfset)}/{len(committal)}"

def canon_verdict(full_text):
    try:
        prem, concl = extract_fol(full_text)
        if not concl: return "None"
        th, c = fol_to_smt(prem, concl)
        v, _ = z3verdict(th, c, 5.0, tolerant=True)
        return str(v)
    except Exception:
        return "None"

def score(path):
    rows = {json.loads(l)["id"]: json.loads(l) for l in open(path) if l.strip()}
    ids = [i for i in cfset if i in rows]                # fixed 222 present
    comm = [i for i in ids if i in committal]            # fixed 92
    cf_ok = comm_ok = 0
    stored_cf_ok = 0                                     # for delta vs inst2
    for i in ids:
        gold = cfset[i]["gold_answer"]
        canon = canon_verdict(rows[i]["full_text"])
        ok = (canon == gold)
        if ok: cf_ok += 1
        if i in committal and ok: comm_ok += 1
        if rows[i].get("answer_correct"): stored_cf_ok += 1
    return (round(100*cf_ok/len(ids), 1), round(100*comm_ok/len(comm), 1),
            round(100*stored_cf_ok/len(ids), 1), len(ids), len(comm))

def tag(f):
    return os.path.basename(f).replace("eval_cf_", "").replace(".jsonl", "")

files = sorted(glob.glob(os.path.join(args.dir, "eval_cf_*.jsonl")))
print(f"{'tag':22s} {'CFacc':>7s} {'comm92':>7s} {'stored':>7s} {'Δcanon-stored':>14s}")
results = {}
for f in files:
    cf, comm, stored, n1, n2 = score(f)
    results[tag(f)] = (cf, comm)
    d = round(cf - stored, 1)
    flag = "✓" if abs(d) < 0.05 else ("~" if abs(d) <= 1.0 else "✗")
    print(f"{tag(f):22s} {cf:7.1f} {comm:7.1f} {stored:7.1f} {d:+13.1f} {flag}", flush=True)

json.dump(results, open(os.path.join(args.dir, "canonical_cf_results.json"), "w"), indent=2)
print(f"\nwrote {args.dir}/canonical_cf_results.json ({len(results)} tags)")
