"""Reproduce live score tables and paired bootstrap. Only compare matching seeds and example ids."""
import datetime,json,pathlib,collections,subprocess,os,sys
import numpy as np
P=pathlib.Path
plan=json.load(open('plan.json'))
arms=plan['arms'];seeds=plan['seeds']
titles=dict(verdict='Verdict',uniform4='Uniform probes',disagree4='Random disagreement',active4='Balanced disagreement',consensus='Consensus',qa_active='Active QA',qa_uniform='Random QA',full='Gold supervision',anchor='Shared model',best_cf='Oracle reranking')
fields=['valid','correct','rule_f1','all_probes','reuse','decided','exact']
names=['Valid','Answer','Rule F1','All probes','Reuse','Decided','Exact']
def get(arm,seed,ds):
 key=arm if arm=='anchor' else f'{arm}_s{seed}'
 p=P(f'runs/{key}.{ds}.metrics.json')
 if not p.exists():return
 a=json.loads(p.read_text());assert a['ds']==ds
 return {x['id']:x['metrics'] for x in a['results']}
def col(d,k):return np.array([v.get(k,np.nan) for _,v in sorted(d.items())])*100
def pair(x,y,k):
 assert len(x)==len(y) and all(set(a)==set(b) for a,b in zip(x,y))
 d=np.stack([col(a,k)-col(b,k) for a,b in zip(x,y)])
 d=d[:,~np.isnan(d).any(axis=0)];v=d.mean(axis=0)
 rng=np.random.default_rng(1701);boot=v[rng.integers(0,len(v),(5000,len(v)))].mean(1)
 return dict(mean=v.mean(),lo=np.percentile(boot,2.5),hi=np.percentile(boot,97.5),deltas=d.mean(1).tolist(),n=len(v))
def fmt(x):return f'{x:.1f}' if np.isfinite(x) else '—'
def write(p,s):
 p=P(p);tmp=p.with_suffix(f'.{os.getpid()}.tmp');tmp.write_text(s);tmp.replace(p)
def report():
 doc=['# Verification and post-training','',datetime.datetime.now().astimezone().isoformat(timespec='minutes'),'']
 lines=[];export={}
 n=sum(l.endswith(b'\n') for l in open('runs/pool.jsonl','rb')) if P('runs/pool.jsonl').exists() else 0
 doc+=['The candidate pool contains %d of 12,288 requested generations. The worker is %s.'%(n,('finished' if P('runs/finished').exists() else 'scheduled or in progress, see logs/worker.log and logs/common.log')),'','## Development pilot','','On the first 96 ProofWriter development theories the untrained model gave 5 executable outputs. The 48-example format warm-up gave 95 correct answers and 90 exact normalized matches. After a further 32 paraphrased training worlds, the shared initialization answered 49/96 NatLang development questions correctly, with 2/96 exact matches. No pilot example is used for training.','']
 p=P('runs/select73/summary.json')
 if not p.exists() and P('runs/preview/summary.json').exists():
  partial=json.load(open('runs/preview/summary.json'))
  doc+=['## Training pool preview','',f"Length-sorted partial sample of {partial['worlds']} training worlds. {partial['counts']['accepted']} have an eligible answer. **Selection only.** No held-out gain can be inferred from these measurements.",'','|Selector|Rule F1|Extra labels per retained world|','|---|---:|---:|']
  for a in ['verdict','uniform4','disagree4','active4','consensus']:
   value=partial['arms'][a]
   doc.append('|%s|%.1f|%.2f|'%(titles[a],value['rule_f1']*100,value['queries']))
  doc+=['']
 if p.exists():
  s=json.load(p.open());c=s['counts']
  doc+=['## Selection on training worlds, seed 73','',f"{c['accepted']} of {s['worlds']} worlds have an eligible program. {c['disagree']} contain at least two eligible programs with different fresh-entity behavior. Scores below refer to selected training examples only. QA selectors see a subset of reuse labels, so their training reuse scores are optimistic.",'','|Selection|Rule F1|Reuse|Changed (%)|Mean labels|','|---|---:|---:|---:|---:|']
  for arm in [*arms,'best_cf']:
   if arm=='full':continue
   v=s['arms'][arm]
   doc.append('|%s|%.1f|%.1f|%.1f|%.2f|'%(titles[arm],100*v['rule_f1'],100*v['reuse'],100*v['changed'],v['queries']))
  doc+=['','Oracle reranking uses the entire reference signature. Its exhaustive cost is excluded from the label counter.','']
 for ds in ['nldev',*plan['test']]:
  groups={};rows=[];stats={};scores={}
  for a in ['anchor']+arms+['best_cf']:
   g={s:d for s in seeds if (d:=get(a,s,ds)) is not None}
   if not g:continue
   if a=='anchor':g={seeds[0]:g[seeds[0]]}
   groups[a]=g
   vals=[]
   for k in fields:
    v=[np.nanmean(col(d,k)) for d in g.values() if k in next(iter(d.values()))]
    vals.append(fmt(np.mean(v)) if v else '—')
    if v:scores.setdefault(a,{})[k]=v
   rows.append('|'+titles[a]+'|'+str(len(g))+'|'+'|'.join(vals)+'|')
  if not rows:continue
  doc+=['## '+dict(nldev='Development',natlang='NatLang test',test='ProofWriter depth-5 test',pronto='ProntoQA test')[ds],'','|Arm|Seeds|'+'|'.join(names)+'|','|---|'+'---:|'*(len(fields)+1),*rows,'']
  if 'active4' in groups:
   for ref in ['verdict','uniform4','disagree4','consensus','qa_active','full']:
    if ref not in groups:continue
    common=sorted(set(groups['active4']) & set(groups[ref]))
    if not common:continue
    for metric in ['rule_f1','correct','reuse','exact','valid','all_probes']:
     if metric not in scores['active4']:continue
     res=pair([groups['active4'][s] for s in common],[groups[ref][s] for s in common],metric)
     stats[ref+'_'+metric]=res
     if ref in ['verdict','uniform4','disagree4'] and metric==('rule_f1' if 'rule_f1' in scores['active4'] else 'correct'):
      doc+=['Balanced disagreement minus %s on %s is %+.2f points (paired 95%% interval %+.2f to %+.2f). Seed deltas %s.'%(titles[ref],metric,res['mean'],res['lo'],res['hi'],', '.join('%+.2f'%v for v in res['deltas'])),'']
  export[ds]=dict(scores=scores,stats=stats)
  if ds=='natlang' and all(len(groups.get(a,{}))==len(seeds) for a in arms):
   lines+=['\\begin{tabular}{lrrrrr}','\\toprule','Training source & Answer & Rule F1 & All probes & Reuse & Exact \\\\','\\midrule']
   for a in ['anchor']+arms:
    lines.append(titles[a]+' & '+' & '.join(fmt(np.mean(scores[a][k])) for k in ['correct','rule_f1','all_probes','reuse','exact'])+' \\\\')
   lines+=['\\bottomrule','\\end{tabular}']
 doc+=['Scores are percentages. Intervals use 5,000 paired resamples of worlds after averaging matched seed differences. They condition on the shared sample pool and fitted models. One shared starting model is used for all arms. See protocol.md for the outcomes and paper/archive.md for the separate archived run analysis.']
 write('STATUS.md','\n'.join(doc)+'\n');write('paper/comparisons.json',json.dumps(export,indent=2))
 if lines:write('paper/revision/generated.tex','\n'.join(lines)+'\n')
if __name__=='__main__':report()
