from pathlib import Path
import itertools,random,subprocess,sys,datetime,time,fcntl,json
from logic import parse, target
from score import signature
from select_pool import read_groups
P=Path
seeds=(73,137,293)
budgets=(128,32)
arms=('rescue','disputed','random','eligible','only')
dir=P('runs/allocation')
def prepare():
 dir.mkdir(exist_ok=True)
 e={x['id']:x for x in json.load(open('data/nltrain.json'))[32:1568]}
 pool=read_groups('runs/pool.jsonl')
 assert len(pool)==1536 and set(e)==set(pool)
 signatures={}
 for r in json.load(open('runs/select73/records.json')):
  k=r['id'];byj={v['j']:v['text'] for v in pool[k]}
  signatures[k]=[signature(parse(byj[c['j']])[0]) for c in r['candidates']]
 scores={k:sum((x^y).bit_count() for x,y in itertools.combinations(s,2))/(5120*max(1,len(s)*(len(s)-1)//2)) for k,s in signatures.items()}
 assert sum(x>0 for x in scores.values())==953
 for seed in seeds:
  raw=json.load(open(f'runs/select{seed}/verdict.json'))
  keys=[x['id'] for x in raw];ok=set(keys)
  assert ok==set(scores) and len(ok)==len(raw)==1284
  def shuffle(ls,salt):
   z=sorted(ls);random.Random(f'{seed}-{salt}').shuffle(z);return z
  order=shuffle(e,'draw')
  policy={'random':order,'eligible':[k for k in order if k in ok],'rescue':[k for k in order if k not in ok],'disputed':sorted((k for k in order if scores.get(k,0)>0),key=lambda k:-scores[k]),'only':order}
  for b in budgets:
   for arm in arms:
    ids=policy[arm][:b];labels=set(ids)
    assert len(labels)==b
    fresh=[k for k in ids if k not in ok]
    replace=dict(zip(shuffle(ok-labels,'replacement'),fresh))
    samples=[]
    for z in raw:
     k=replace.get(z['id'],z['id'])
     if k in labels:samples.append(dict(id=k,text=target(e[k]),gold=True))
     elif arm!='only':samples.append(dict(id=k,text=z['text'],gold=False))
    assert len(set(z['id'] for z in samples))==len(samples)==(b if arm=='only' else 1284)
    assert {z['id'] for z in samples if z['gold']}==labels
    (dir/f'{arm}{b}_s{seed}.json').write_text(json.dumps(samples))
def run():
 lock=open(dir/'queue.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 stop=datetime.datetime.fromisoformat('2026-12-26T19:00:00-05:00').timestamp()
 def check():
  if P('STOP').exists() or time.time()>stop:sys.exit(0)
 while not P('runs/replay_finished').exists():
  check()
  if subprocess.run(['tmux','has-session','-t','=verifier_retention'],capture_output=True).returncode!=0:raise RuntimeError('Check replay worker')
  time.sleep(20)
 for b in budgets:
  for seed in seeds:
   for arm in arms:
    path=str(dir/f'{arm}{b}_s{seed}')
    def call(*args):
     check();print(datetime.datetime.now(),args,flush=True)
     subprocess.run([sys.executable,*args],check=True)
    if not P(path+'/recipe.json').exists():call('fit.py','--file',path+'.json','--ds','nltrain','--ad','runs/anchor','--seed',str(seed),'--lr','0.00006','--out',path)
    if not P(path+'.pwextra.metrics.json').exists():call('allocation.py','eval',path)
    call('allocation_report.py')
 (dir/'finished').write_text(str(time.time()))
if __name__=='__main__':
 if sys.argv[1]=='prepare':prepare()
 if sys.argv[1]=='queue':run()
 if sys.argv[1]=='eval':
  import battery
  battery.sizes['pwextra']=635
  battery.battery(sys.argv[2],['natlang','pwextra'])
