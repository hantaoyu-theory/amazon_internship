"""Evaluate one adapter chain on each scheduled split with greedy decoding."""
import sys,pathlib,json
from generate import run,load
from score import report
P=pathlib.Path
sizes=dict(nldev=240,natlang=482,test=300,pronto=300)
def paths(ad,ds):return P(ad+'.'+ds+'.jsonl')
def done(ad,ds):
 p=paths(ad,ds).with_suffix('.metrics.json')
 return p.exists() and len(json.loads(p.read_text())['results'])==sizes[ds]
def battery(ad,sets,batch=96,base='models/Qwen3-1.7B'):
 todo=[d for d in sets if not done(ad,d)]
 if not todo:return
 m,t=load(base,ad)
 for ds in todo:
  p=paths(ad,ds);run(m,t,ds,str(p),sizes[ds],batch=batch,limit=512)
  expected={v['id'] for v in json.load(open('data/'+ds+'.json'))[:sizes[ds]]}
  actual=[json.loads(l)['id'] for l in p.open()]
  assert len(actual)==len(expected) and set(actual)==expected
  report(ds,p)
if __name__=='__main__':battery(sys.argv[1],sys.argv[2:])
