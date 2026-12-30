from score import *
from select_pool import U,choose
import numpy as np
import hashlib
def check():
 assert len(U)==5120
 rng=random.Random(7);n=0
 primary=[]
 for ds in ['nltrain','nldev','natlang','train','dev','test','pronto']:
  d=json.load(open(f'data/{ds}.json'));assert len(d)==len(set(x['id'] for x in d))
  print(ds,len(d),hashlib.sha256(open(f'data/{ds}.json','rb').read()).hexdigest())
  text=set();theories=set()
  for e in d:
   r,q=parse(target(e));k=solve(ground(r));assert ask(k,q)==e['y']
   assert all(ask(k,a)==y and a not in (q,flip(q)) for a,y,_ in e['other'])
   text.add(tuple(e['text']));theories.add(tuple(sorted(r)))
  if e.get('nl'):
   for x,y in primary:assert not (x&text or y&theories)
   primary.append((text,theories))
   for e in rng.sample(d,36):
    m,sig,k=evaluate(e,target(e));assert min(m.values())==1,(e,m)
    g=ground(parse(target(e))[0],[PROBE])
    for w in rng.sample(range(N),37):
     inp=[p+'('+PROBE+')' for i,p in enumerate(V) if (w>>i)&1]
     k=solve(g,facts=inp)
     for i,p in enumerate(V):
      want=(p+'('+PROBE+')' in k) and not (w>>i)&1
      assert want==((sig>>(i*N+w))&1)
      n+=1
 for bad in ['bad','red(x)\n? red(bob)','red(joe)\n? red(x)','blue(x) -> red(y z) !\n? blue(alice)']:
  try:parse(bad)
  except ValueError:pass
  else:raise AssertionError(bad)
 assert solve(ground([clause('red(jane)'),clause('!red(jane)')])) is None
 y=np.array([[0,0,0],[1,1,0],[1,0,0],[0,0,1]])
 seen=[]
 def oracle(j):seen.append(j);return y[1,j]
 steps,labs=choose(y,oracle,'active',rng,4)
 assert seen==[0,1] and steps[-1][0]==1
 print('Checked',n,'individual probe bits. Passed.')
if __name__=='__main__':check()
