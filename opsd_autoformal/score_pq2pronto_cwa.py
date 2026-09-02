import json, sys
from math import comb
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,"core"); sys.path.insert(0,".")
from verify import extract_fol
from fol_to_tptp import verdict_e
def score_row(row):
    g=str(row.get("gold_answer")); prem,concl=extract_fol(row.get("full_text","") or "")
    try: v,_=verdict_e(prem,concl,timeout=3); v=str(v)
    except Exception: v="None"
    cwa = v if v in ("True","False") else "False"     # closed-world: not-provable => False
    return 1 if cwa==g else 0
def p4(c):
    t=0.0; nb=0
    for i in range(0,len(c),8): cc=sum(c[i:i+8]); t+=comb(cc,4)/comb(8,4); nb+=1
    return round(100*t/nb,1)
TS=[("1.7b","1.7B"),("4b","4B"),("8b","8B")]; MS=[("sft","CD"),("opd","OPCD")]
COLS=["gold","base_syntax","base_xor","base_fadrop","base_fascope","base_coref"]; INSTR=COLS[1:]
res={}
with ProcessPoolExecutor(max_workers=96) as ex:
  for T,_ in TS:
    for P in ["base"]+COLS:
      for M,_m in MS:
        f=f"results/eval_pq2pronto_qwen3_1.7b_seeing_{T}_{P}_{M}.jsonl"
        rows=[json.loads(l) for l in open(f)]
        cr=list(ex.map(score_row, rows, chunksize=8))
        res[f"{T}|{P}|{M}"]={"cwa_pass4":p4(cr),"cwa_acc":round(100*sum(cr)/len(cr),1),"n":len(rows)}
        print(f"scored {T} {P} {M}: cwa_p4={res[f'{T}|{P}|{M}']['cwa_pass4']}", flush=True)
json.dump(res,open("results/pq2pronto_cwa.json","w"),indent=1)
def sgn(x):
    x=x+0.0
    return "+0.0" if abs(x)<0.05 else (f"+{x:.1f}" if x>0 else f"{x:.1f}")
L=[r"\multicolumn{10}{l}{\textbf{ProverQA $\to$ ProntoQA}} \\", r"\hline"]
for T,tl in TS:
  rr=[]
  for M,ml in MS:
    base=res[f"{T}|base|{M}"]["cwa_pass4"]
    dl={p:round(res[f'{T}|{p}|{M}']["cwa_pass4"]-base,1) for p in COLS}
    av=round(sum(dl[p] for p in INSTR)/5,1); bs=round(max([base]+[res[f'{T}|{p}|{M}']["cwa_pass4"] for p in COLS]),1); md=max(dl.values())
    cl=[(r"$\textbf{%s}$"%sgn(dl[p]) if dl[p]==md else f"${sgn(dl[p])}$") for p in COLS]
    rr.append((ml,cl,f"${sgn(av)}$",r"$\textbf{%.1f}$"%bs))
  for j,(ml,cl,a,b) in enumerate(rr):
    tc=r"\multirow{2}{*}{%s}"%tl if j==0 else ""
    L.append(f"  {tc} & {ml} & "+" & ".join(cl)+f" & {a} & {b} "+r"\\")
  L.append(r"  \hline")
print("\n===LATEX===\n"+"\n".join(L))
