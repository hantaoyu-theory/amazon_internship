import pathlib,glob,json,random,re,collections
import pyarrow.parquet as pq
from logic import *
def atom(a):
 s,v,o,n=a
 s='x' if s in ('something','someone') else s.replace(' ','_').lower()
 o=o.replace(' ','_').lower()
 return ('!' if n!='+' else '')+(f'{o}({s})' if v=='is' else f'{v}({s},{o})')
def rule(x):
 a=[atom(m) for m in re.findall(r'\("([^"]+)" "([^"]+)" "([^"]+)" "([+~-])"\)',x['representation'])]
 assert len(a)==x['representation'].count('("') and a,x
 return render((a[:-1],a[-1]))
def read(ds,split):return pq.read_table(glob.glob(f'data/{ds}/{split}*parquet')[0]).to_pylist()
seen=set()
def pw(ds,split):
 rng=random.Random(71);rows=read(ds,split);rng.shuffle(rows);exs=[];cnt=collections.Counter()
 for r in rows:
  items=[x for k in ['triples','rules'] for x in r[k].values() if x]
  qs=[x for x in r['questions'].values() if x]
  ident=tuple(sorted(x['text'] for x in items))
  if ident in seen:cnt['duplicate']+=1;continue
  if ds=='pw':rng.shuffle(items)
  gold=[rule(x) for x in items];ks=solve(ground([clause(s) for s in gold]))
  if ks is None or any(ask(ks,rule(x))!=x['answer'] for x in qs):cnt['disagree']+=1;continue
  # Choose a single nontrivial primary query per world, with unknown controls.
  ans=['True','False','Unknown'][len(exs)%3]
  pool=[x for x in qs if x['answer']==ans and (ans=='Unknown' or x['QDep']>0)]
  if not pool:cnt['no_query']+=1;continue
  q=rng.choice(pool)
  seen.add(ident)
  ex=dict(id=r['id'],text=[r['theory']] if ds=='nl' else [x['text'] for x in items],gold=gold,q=rule(q),query=q['question'],y=ans,depth=q['QDep'],nl=ds=='nl',other=[[rule(x),x['answer'],x['QDep']] for x in qs if rule(x) not in (rule(q),flip(rule(q)))])
  assert ask(solve(ground(parse(target(ex))[0])),ex['q'])==ans
  exs.append(ex)
 print(ds,split,len(exs),cnt,collections.Counter(x['depth'] for x in exs))
 return exs
def pt(split):
 def singular(a):return a[:-2] if a.endswith('uses') else a
 def st(s):
  m=re.fullmatch(r'(Each |Every )?(\w+) (?:are|is) (not )?(?:an? )?(\w+)',s)
  if not m:raise ValueError(s)
  a,b,c,d=m.groups();v=('!' if c else '')+singular(d)
  return f'{singular(b.lower())}(x) -> {v}(x)' if a or ' are ' in s else f'{v}({b.lower()})'
 out=[]
 for i,r in enumerate(read('pt',split)):
  s,q=r['question'].split('True or false:');t=s.strip().rstrip('.').split('. ');q=q.strip().rstrip('.')
  try:gold=list(map(st,t));a=st(q);y=ask(solve(ground([clause(s) for s in gold])),a)
  except ValueError:continue
  if y.lower()!=str(r['answer']).lower():continue
  out.append(dict(id=f'pt-{split}-{i}',text=[s+'.' for s in t],gold=gold,q=a,query=q+'.',y=y,depth=-1,other=[]))
 random.Random(71).shuffle(out);print('pt',split,len(out));return out
if __name__=='__main__':
 for n,d in [('train',pw('pw','train')),('dev',pw('pw','dev')),('test',pw('pw','test')),('natlang',pw('nl','test')),('pronto',pt('test'))]:
  pathlib.Path(f'data/{n}.json').write_text(json.dumps(d))
