"""Exact bit parallel execution on all attribute subsets. One bit per input assignment."""
from logic import *
import json,sys,pathlib,collections,statistics
V='big blue cold green kind nice red rough round young'.split()
PROBE='fresh_verification_individual'
N=1<<len(V)
ALL=(1<<N)-1
GIVEN=[sum(1<<world for world in range(N) if (world>>i)&1) for i in range(len(V))]
UNIVERSE=sum((ALL^x)<<(N*i) for i,x in enumerate(GIVEN))
def bits(gr):
 # Retain constants, existing facts and rules. Tests intervene by adding facts only.
 known=collections.defaultdict(int)
 for i,p in enumerate(V):known[p+'('+PROBE+')']=GIVEN[i]
 changed=True
 while changed:
  changed=False
  for _,b,h in gr:
   mask=ALL
   for a in b:mask &= known[a]
   if mask & ~known[h]:known[h]|=mask;changed=True
 conflict=0
 for s,x in list(known.items()):
  if s.startswith('!'):conflict |= x & known[flip(s)]
 if conflict:return None
 return sum((known[p+'('+PROBE+')'] & ~GIVEN[i])<<(N*i) for i,p in enumerate(V))
def signature(rules):
 if any(PROBE in a for b,h in rules for a in (*b,h)):return None
 return bits(ground(rules,[PROBE]))
def f1(a,b):
 if a is None:return 0.
 den=a.bit_count()+b.bit_count()
 return 2*(a&b).bit_count()/den if den else 1.
def sf(a,b):return 2*len(a&b)/(len(a)+len(b)) if a or b else 1.
def truth(e):
 g=list(map(clause,e['gold']))
 return (g,signature(g) if e.get('nl') else None)
def evaluate(e,text,gold=None):
 g,t=gold if gold else truth(e)
 m=dict(valid=0,correct=0,exact=0,clause_f1=0.,query=0,rule_overlap=0.,fact_overlap=0.)
 if e.get('nl'):m.update(rule_f1=0.,all_probes=0.,probe_valid=0.)
 others=e['other']
 if others:m.update(reuse=0.,decided=0.,unknown=0.)
 try:
  r,q=parse(text);k=solve(ground(r))
  if k is None:raise ValueError('inconsistent')
 except (ValueError,IndexError,RecursionError):return m,None,None
 m.update(valid=1,correct=int(ask(k,q)==e['y']),query=int(q==e['q']),exact=int(set(g)==set(r) and q==e['q']),clause_f1=sf(set(r),set(g)))
 for field,rule in [('rule_overlap',True),('fact_overlap',False)]:
  m[field]=sf({x for x in r if bool(x[0])==rule},{x for x in g if bool(x[0])==rule})
 if others:
  for field,select in [('reuse',lambda y:True),('decided',lambda y:y!='Unknown'),('unknown',lambda y:y=='Unknown')]:
   a=[ask(k,s)==y for s,y,d in others if select(y)]
   if a:m[field]=sum(a)/len(a)
   else:m.pop(field,None)
 v=None
 if e.get('nl'):
  v=signature(r);m.update(rule_f1=f1(v,t),all_probes=int(v==t),probe_valid=int(v is not None))
 return m,v,k
def avg(rows):
 return {k:statistics.mean(x[k] for x in rows if k in x) for k in rows[0]}
def report(ds,file):
 d={e['id']:e for e in json.load(open(f'data/{ds}.json'))};results=[]
 for line in open(file):
  v=json.loads(line);e=d[v['id']];m,_,_=evaluate(e,v['text'])
  results.append(dict(id=e['id'],label=e['y'],depth=e['depth'],metrics=m))
 scores=avg([v['metrics'] for v in results])
 print(file,len(results),{k:round(v*100,2) for k,v in scores.items()})
 p=pathlib.Path(file).with_suffix('.metrics.json')
 p.with_suffix('.tmp').write_text(json.dumps(dict(ds=ds,results=results,mean=scores)))
 p.with_suffix('.tmp').replace(p)
if __name__=='__main__':
 for f in sys.argv[2:]:report(sys.argv[1],f)
