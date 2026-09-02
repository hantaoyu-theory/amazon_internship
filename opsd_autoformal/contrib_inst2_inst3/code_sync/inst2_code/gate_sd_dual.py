"""Dual-scorer gate for the Qwen3 ProverQA self-distill grid: for each (privilege,size) cell, find the
z3-peak checkpoint, then report BOTH fixed-z3 accuracy AND Vampire accuracy on that peak file (they should
agree within ~1pt — cross-solver validation). Also the committal-92 peak (z3+vampire). Sources span the 3
instances. Writes results/sd_proverqa_dual.json."""
import json, glob, sys, os, re
sys.path.insert(0, "core")
from verify import extract_fol, verdict as z3v
from fol_to_smt import fol_to_smt
from fol_to_tptp import verdict_e

def _p(ft, scorer):
    try:
        p, c = extract_fol(ft)
        if not c: return "None"
        if not isinstance(p, list): p = [p] if p else []
        if scorer == "z3": return str(z3v(*fol_to_smt(p, c), 5.0, tolerant=True)[0])
        return str(verdict_e(p, c, timeout=5.0)[0])
    except Exception: return "None"

def z3_acc(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    return (round(100*sum(1 for r in rows if _p(r["full_text"],"z3")==r["gold_answer"])/len(rows),1), len(rows)) if rows else (None,0)
def vamp_acc(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    return round(100*sum(1 for r in rows if _p(r["full_text"],"v")==r["gold_answer"])/len(rows),1) if rows else None

SRC = ["results/eval_{tag}_{p}_{s}_s*.jsonl",
       "inbox/inst2/selfdistill/eval_{tag}_{p}_{s}_s*.jsonl",
       "inbox/inst3/selfdistill/eval_{tag}_{p}_{s}_s*.jsonl"]

def peak_file(p, s, tag="sd"):
    best=None; bz=-1
    for g in SRC:
        for f in glob.glob(g.format(tag=tag, p=p, s=s)):
            a,_=z3_acc(f)
            if a is not None and a>bz: bz=a; best=f
    return best, bz

print(f"{'priv':9s}{'size':6s}{'z3':>7s}{'vampire':>9s}{'z3-comm':>9s}{'v-comm':>8s}  file")
out={}
for p in ["gold","skel","vocab","ladder"]:
    out[p]={}
    for s in ["1.7b","4b","8b","14b","32b"]:
        if p=="ladder" and s=="32b": continue
        pf, z = peak_file(p, s)
        if not pf: print(f"{p:9s}{s:6s}{'—':>7s}"); out[p][s]=None; continue
        v = vamp_acc(pf)
        # committal: the cf_ file at the SAME peak step
        st = re.search(r"_s(\d+)\.jsonl", pf); step = st.group(1) if st else None
        cff = pf.replace("eval_sd_", "eval_cf_sd_")
        zc = vc = None
        if os.path.exists(cff):
            rows={json.loads(l)["id"]:json.loads(l) for l in open(cff)}
            cfset={x["id"]:x for x in json.load(open("data/proverqa_cf_eval.json"))}
            comm=[i for i,x in cfset.items() if x["gold_answer"]!="Unknown" and i in rows]
            if comm:
                zc=round(100*sum(1 for i in comm if _p(rows[i]["full_text"],"z3")==cfset[i]["gold_answer"])/len(comm),1)
                vc=round(100*sum(1 for i in comm if _p(rows[i]["full_text"],"v")==cfset[i]["gold_answer"])/len(comm),1)
        out[p][s]={"z3":z,"vamp":v,"z3_comm":zc,"v_comm":vc,"step":step}
        print(f"{p:9s}{s:6s}{z:>7}{(v if v is not None else '—'):>9}{(zc if zc is not None else '—'):>9}{(vc if vc is not None else '—'):>8}  {pf.split('/')[-1]}", flush=True)
json.dump(out, open("results/sd_proverqa_dual.json","w"), indent=2)
print("\nwrote results/sd_proverqa_dual.json")
