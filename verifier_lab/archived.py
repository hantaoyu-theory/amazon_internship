from pathlib import Path
import numpy as np,json,math,csv
root=Path('archive/opsd_autoformal/results/errorbars')
names={'pq':'ProverQA','pw':'ProofWriter','pr':'ProntoQA'}
targets={'pq':'pw','pw':'pq','pr':'pq'}
priv={'pq':'base_coref','pw':'base_fadrop','pr':'base_syntax'}
def metrics(x):
 p=np.array([math.comb(c,4)/70 for c in x])
 return np.array([x.mean()/8,(x>0).mean(),p.mean(),(x==8).mean(),(p*(x!=8)).mean()])*100
def get(dataset,model,tgt,k):
 f=root/f'{dataset}trained_{model}_{k}_opd__{names[tgt]}.json'
 info=json.loads(f.read_text());counts=np.asarray(info['c_i'])
 assert len(counts)==300 and abs(metrics(counts)[2]-info['mean_pass4'])<.011
 return counts
def main():
 out=[]
 for name,model in [('Q4','qwen3_1.7b_seeing_4b'),('Q8','qwen3_1.7b_seeing_8b'),('O32','olmo3_7b_seeing_32b')]:
  for src,tgt in targets.items():
   if name=='O32' and src=='pr':continue
   for target in [src,tgt]:
    a,b,c=[get(src,model,target,k) for k in ['base','gold',priv[src]]]
    m=metrics(c)-metrics(b)
    out.append([name,names[src],names[target],*[round(x,2) for x in m],*[round(x,2) for x in metrics(b)-metrics(a)]])
 with open('paper/archive.csv','w') as f:
  w=csv.writer(f);w.writerow(['teacher','source','target']+[p+k for p in ['instruction_minus_gold_','gold_minus_base_'] for k in ('avg8','atleast1','all4','all8','partial4')]);w.writerows(out)
 lines=['# Archived run analysis','', 'Instruction minus gold in percentage points. The middle columns count problems solved at least once, by all four draws without replacement, and by all eight draws, respectively. The last column isolates the contribution of problems with four through seven successes to the four-draw difference. The two rightmost columns add to the four-draw difference up to rounding.','', '|Teacher|Source → target|Mean|≥1/8|All 4|8/8|Partial contribution|','|---|---|---:|---:|---:|---:|---:|']
 for row in out[1::2]:
  lines+=['|%s|%s → %s|%+.1f|%+.1f|%+.1f|%+.1f|%+.1f|'%tuple(row[:8])]
 lines+=['','Recomputed from the c_i counts in the archived errorbars directory at b075ab6. These are separate rescoring runs. Their values can differ from the published tables. There are no stable cross-run problem identifiers in those files, so these comparisons use marginal distributions only. They cannot establish which specific problems changed or whether a correct translation is faithful. See archive.csv for all in-domain and transfer results.']
 Path('paper/archive.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
