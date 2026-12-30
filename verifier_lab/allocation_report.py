from allocation import arms,seeds,budgets,dir,P
from summarize import get,write,pair,col,np
import datetime
doc=['# How should we spend a limited post-training annotation budget?','',datetime.datetime.now().astimezone().isoformat(timespec='minutes'),'','Exploratory study. See allocation.md. Values are means in percent over completed seeds. The gold-only baseline has fewer updates. All other methods use 161 updates per seed.','', '|Extra full solutions|Policy|Seeds|Rule F1|Answer|Reuse|Relational accuracy|','|---:|---|---:|---:|---:|---:|---:|']
labels={'rescue':'No eligible output','disputed':'Most disagreement','random':'Random from all','eligible':'Random eligible','only':'Random gold only'}
notes=[]
for b in budgets:
 groups={}
 for a in arms:
  pairs=[]
  for seed in seeds:
   name='allocation/'+a+str(b)
   n,t=get(name,seed,'natlang'),get(name,seed,'pwextra')
   if not n or not t:continue
   assert len(n)==482 and len(t)==635
   pairs.append((n,{k:v for k,v in t.items() if k.startswith('Rel')}))
  if pairs:
   groups[a]=[x[0] for x in pairs]
   vals=[np.mean([col(x[i],k) for x in pairs]) for i,k in [(0,'rule_f1'),(0,'correct'),(0,'reuse'),(1,'correct')]]
   doc.append(f'|{b}|{labels[a]}|{len(pairs)}|'+'|'.join(f'{v:.2f}' for v in vals)+'|')
 if all(len(groups.get(a,[]))==3 for a in arms):
  for a,c in [('rescue','disputed'),('rescue','random'),('disputed','random'),('disputed','eligible')]:
   s=pair(groups[a],groups[c],'rule_f1')
   notes.append(f"At {b} labels, {labels[a]} minus {labels[c]} on NatLang rule F1 was {s['mean']:+.2f} points (paired 95% interval {s['lo']:+.2f} to {s['hi']:+.2f}).")
write('ALLOCATION_RESULTS.md','\n'.join(doc+['']+notes)+'\n')
