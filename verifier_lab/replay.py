"""Post hoc control. Replay examples only from the previously seen 48 format examples."""
import pathlib,sys,json,random,time,datetime,subprocess,fcntl
from logic import target
P=pathlib.Path
seeds=[73,137,293]
arms=['full','retention','repeatnl','verdict','active4']
def train(arm,seed):
 from fit import fit
 w=json.load(open('data/train.json'))[:48]
 tr={e['id']:e for e in json.load(open('data/nltrain.json'))}
 rows=[(tr[item['id']],item['text'],1.) for item in json.load(open(f'runs/select{seed}/full.json'))]
 assert len(rows)==1284
 assert arm in ('retention','repeatnl')
 ix=random.Random(seed+1000).sample(range(len(rows)),96)
 for j,i in enumerate(ix[:48]):
  if arm=='retention':rows[i]=(w[j],target(w[j]),1.)
  else:rows[i]=rows[ix[48+j]]
 fit(rows,f'runs/{arm}_s{seed}',ad='runs/anchor',lr=6e-5,seed=seed)
def main():
 lock=open('runs/replay.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 ex=json.load(open('data/test.json'))
 assert len(ex)==935
 P('data/pwextra.json').write_text(json.dumps(ex[300:]))
 for seed in seeds:
  for arm in arms[1:3]+arms[:1]+arms[3:]:
   run=f'runs/{arm}_s{seed}'
   def invoke(*args):
    if P('STOP').exists() or time.time()>=datetime.datetime.fromisoformat('2026-12-26T19:00:00-05:00').timestamp():sys.exit(0)
    print(datetime.datetime.now(),args,flush=True)
    subprocess.run([sys.executable,*args],check=True)
   if not P(run+'/recipe.json').exists():invoke('replay.py','fit',arm,str(seed))
   if not P(run+'.pwextra.metrics.json').exists():invoke('replay.py','eval',run)
   if P('retention_report.py').exists():invoke('retention_report.py')
 P('runs/replay_finished').write_text(str(time.time()))
if __name__=='__main__':
 if len(sys.argv)==1:main()
 elif sys.argv[1]=='fit':train(sys.argv[2],int(sys.argv[3]))
 elif sys.argv[1]=='eval':
  import battery
  battery.sizes['pwextra']=635
  battery.battery(sys.argv[2],['nldev','natlang','pwextra'])
