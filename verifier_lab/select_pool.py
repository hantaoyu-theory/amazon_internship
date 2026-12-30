"""Candidate selection on training data only. Selection logic receives prediction arrays and a query callback."""
from score import *
import numpy as np
import argparse
from itertools import groupby
def unpack(v):
 return np.unpackbits(np.frombuffer(v.to_bytes(N*len(V)//8,'little'),dtype=np.uint8),bitorder='little')
U=np.flatnonzero(unpack(UNIVERSE))
def choose(pred,oracle,mode,rng,budget):
 # candidates in a random order shared by all selectors
 keep=np.arange(len(pred));used=[];steps=[(int(keep[0]),len(keep),0)]
 for i in range(budget):
  eligible=np.ones(pred.shape[1],bool)
  if used:eligible[[j for j,_ in used]]=False
  y=pred[keep]
  if mode!='uniform':
   counts=np.stack([(y==i).sum(0) for i in range(3)])
   gain=len(keep)**2-(counts**2).sum(0)
   eligible &= gain>0
   if mode=='active' and eligible.any():eligible &= gain==gain[eligible].max()
  if eligible.any() and len(keep)>1:
   j=int(rng.choice(np.flatnonzero(eligible)))
   label=oracle(j);used.append((j,int(label)))
   hits=y[:,j]==label
   if hits.any():keep=keep[hits]
  steps.append((int(keep[0]),len(keep),len(used)))
 return steps,used
def proposals(e,cs,oracle_sig,seed,B=8):
 def rnd(name):return random.Random(f"{seed}:{e['id']}:{name}")
 pv=np.stack([unpack(c['sig'])[U] for c in cs])
 # reference read by oracle only, exhaustive scores used solely in evaluation / upper bound.
 oracle=lambda j:(oracle_sig>>int(U[j]))&1
 arms={}
 for mode in ('uniform','disagree','active'):
  steps,labels=choose(pv,oracle,mode,rnd(mode),B)
  for b in [1,2,4,8]:
   j,s,k=steps[b]
   arms[mode+str(b)]=(j,s,[(int(U[q]),v) for q,v in labels[:k]])
 atoms={}
 for a,y,_ in e['other']:
  if a.startswith('!'):a=flip(a);y={'True':'False','False':'True','Unknown':'Unknown'}[y]
  if a in atoms:assert atoms[a]==y
  atoms[a]=y
 # permute original labels and deduplicate query/complement before selecting.
 qa=sorted(atoms);code={'True':1,'False':2,'Unknown':0}
 pred=np.array([[code[ask(c['known'],q)] for q in qa] for c in cs])
 for mode in ('uniform','active'):
  steps,labels=choose(pred,lambda j:code[atoms[qa[j]]],mode,rnd('other'+mode),4)
  j,s,k=steps[4];arms['qa_'+mode]=(j,s,[(qa[q],v) for q,v in labels])
 arms['verdict']=(0,len(cs),[])
 arms['best_cf']=(max(range(len(cs)),key=lambda j:cs[j]['m']['rule_f1']),1,[])
 # Label-free committee baseline
 d=np.stack([np.mean(pv!=p,axis=1) for p in pv])
 arms['consensus']=(int(np.argmin(d.mean(1))),len(cs),[])
 return arms
def read_groups(file,k=8):
 rows=collections.defaultdict(dict)
 for l in open(file):
  if not l.endswith('\n'):break
  c=json.loads(l)
  assert c['j'] not in rows[c['id']]
  rows[c['id']][c['j']]=c
 return {rid:list(v.values()) for rid,v in rows.items() if len(v)==k}
def select(file,out,seed,expected):
 rows=read_groups(file)
 if expected:assert len(rows)==expected,len(rows)
 tr=json.load(open('data/nltrain.json'))[32:];assert set(rows)<=set(e['id'] for e in tr)
 dest=pathlib.Path(out);dest.mkdir(exist_ok=True,parents=True)
 stats=collections.Counter();chosen=collections.defaultdict(list);records=[];base=[]
 for e in tr:
  rid=e['id']
  if rid not in rows:continue
  gt=truth(e);cs=[]
  for c in rows[rid]:
   m,v,k=evaluate(e,c['text'],gt);base.append(m)
   stats['truncated']+=c['truncated']
   if m['correct'] and v is not None and not c['truncated']:
    cs.append(dict(text=c['text'],j=c['j'],m=m,sig=v,known=k))
  stats['n_correct_'+str(len(cs))]+=1
  if not cs:continue
  stats['accepted']+=1
  stats['disagree']+=len(set(c['sig'] for c in cs))>1
  random.Random(f'{seed}:{rid}').shuffle(cs)
  actions=proposals(e,cs,gt[1],seed)
  rec=dict(id=rid,candidates=[dict(j=c['j'],metrics=c['m']) for c in cs],selections={})
  for a,(j,s,labs) in actions.items():
   rec['selections'][a]=dict(index=j,remaining=s,labels=labs)
   chosen[a].append(dict(id=rid,text=cs[j]['text'],j=cs[j]['j']))
  chosen['full'].append(dict(id=rid,text=target(e)))
  records.append(rec)
 summary=dict(worlds=len(rows),counts=dict(stats),mean_raw=avg(base),arms={})
 for a,items in chosen.items():
  (dest/(a+'.json')).write_text(json.dumps(items))
  if a=='full':continue
  scores=[r['candidates'][r['selections'][a]['index']]['metrics'] for r in records]
  m=avg(scores)
  m.update(changed=statistics.mean(r['selections'][a]['index']!=0 for r in records),queries=statistics.mean(len(r['selections'][a]['labels']) for r in records))
  summary['arms'][a]=m
  print(a,*[f'{k}={m[k]:.4f}' for k in ['rule_f1','reuse','clause_f1','changed','queries']])
 (dest/'records.json').write_text(json.dumps(records))
 (dest/'summary.json').write_text(json.dumps(summary,indent=2))
 print(summary['worlds'],stats,summary['mean_raw'])
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k,v in dict(file='runs/pool.jsonl',out='runs/preview',seed=73,expected=0).items():p.add_argument('--'+k,default=v,type=type(v))
 select(**vars(p.parse_args()))
