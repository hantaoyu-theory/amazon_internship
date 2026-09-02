import json, glob, os, re
os.environ["TOKENIZERS_PARALLELISM"]="false"
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
NEAR=8192-80
def audit(f, cap=800):
    rows=[json.loads(l) for i,l in enumerate(open(f)) if i<cap]
    L=[len(x) for x in tok([r.get('full_text','') for r in rows], add_special_tokens=False)['input_ids']]
    n=len(L); L.sort()
    return {"n":n,"trunc_pct":round(100*sum(1 for x in L if x>=NEAR)/n,1),"mean":round(sum(L)/n),"max":L[-1]}
files=[]
for f in sorted(glob.glob("/opt/dlami/nvme/vamp_p4/rollouts/*.jsonl")):
    b=os.path.basename(f)[:-6]
    if b.startswith("PQ_") or b.count("_")<2: continue
    files.append(("IN|"+b,f))
for f in sorted(glob.glob("results/eval_pq2pronto_qwen3_1.7b_seeing_*.jsonl")):
    files.append(("OOD_PQ2PRONTO|"+re.sub(r'.*seeing_','',os.path.basename(f)[:-6]),f))
for f in sorted(glob.glob("/tmp/pw2pq/*_pq.jsonl")):
    files.append(("OOD_PW2PQ|"+os.path.basename(f)[:-9].replace("eval_iclr_pw_",""),f))
out={}
for i,(k,f) in enumerate(files):
    out[k]=audit(f)
    if i%40==0: print(f"..{i}/{len(files)}", flush=True)
json.dump(out, open("results/truncation_audit.json","w"), indent=1)
fl=sorted([(k,v["trunc_pct"]) for k,v in out.items() if v["trunc_pct"]>=5.0], key=lambda x:-x[1])
print(f"AUDITED {len(out)} cells (800-row sample) | flagged >=5%: {len(fl)}")
for k,p in fl: print(f"  {p:5.1f}%  {k}")
print("DONE")
