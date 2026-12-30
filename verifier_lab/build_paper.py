from pathlib import Path as P
import json, csv, subprocess
d=P('paper/revision')
s=P('paper/original/arxiv.tex').read_text().splitlines()
with (d/'supplement.tex').open('w') as f:
 for start in [427,496,552]:
  i=start-1;end=s.index(r'\end{table}',i)
  f.write('\n'.join(s[i:end+1]).replace(r'\par\vspace{-12pt}','').replace(r'\begin{table}[t]',r'\begin{table}[!ht]')+'\n')
with (d/'old.tex').open('w') as f:
 for a,b,c,*vals in list(csv.reader(open('paper/archive.csv')))[1:]:
  if b==c:continue
  print(a,'&',b,r'$\to$',c,'&',' & '.join(f'{float(x):+.1f}' for x in vals[:5]),r'\\',file=f)
out=[]
p=P('runs/select73/summary.json')
if p.exists():
 v=json.load(open(p));t=v['counts']
 out+=[r'\paragraph{Candidate selection.} Of the 1,536 sampled training worlds, %d had at least one eligible translation. In %d of these, eligible translations differed on at least one intervention. Using the first tie-breaking seed, mean rule F1 on selected training programs was %.1f for verdict selection, %.1f for uniform probes and %.1f for balanced disagreement. The latter consumed %.2f labels per retained world on average. These are selection measurements on the shared training pool. The question of generalization concerns fresh generations after training.'%(t['accepted'],t['disagree'],*(100*v['arms'][a]['rule_f1'] for a in ['verdict','uniform4','active4']),v['arms']['active4']['queries'])]
if (d/'generated.tex').exists():
 v=json.load(open('paper/comparisons.json'))['natlang']['stats']
 out+=[r'\begin{table}[!ht]\centering\small\input{generated}\caption{Held-out NatLang scores in percent across three fine-tuning seeds. All probes requires agreement on every tested consequence. Exact compares normalized clauses and query.}\end{table}']
 for key,ref in [('verdict','verdict selection'),('uniform4','uniform sampling'),('disagree4','random disagreement')]:
  r=v[key+'_rule_f1']
  out+=[r'The rule F1 difference between balanced disagreement and %s was $%+.2f$ points (paired 95\%% interval $[%+.2f,%+.2f]$).'%(ref,r['mean'],r['lo'],r['hi'])]
else:out+=[r'\paragraph{Study status.} This working draft reports the archive reanalysis and development measurements. The controlled post-training comparison is in progress.']
(d/'results.tex').write_text('\n'.join(out))
subprocess.run(['../../tools/tectonic','-X','compile','--untrusted','draft.tex'],cwd=d,check=True)
