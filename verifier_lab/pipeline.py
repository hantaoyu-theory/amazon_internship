"""Idempotent sequential worker, controlled by a local deadline. Execute with env.sh sourced."""
import time,datetime,sys,pathlib,subprocess,json,fcntl,traceback,os,hashlib,shlex
P=pathlib.Path
stop=datetime.datetime.fromisoformat('2026-12-26T19:00:00-05:00').timestamp()
plan=json.load(open('plan.json'));arms=plan['arms'];seeds=plan['seeds']
def event(msg):
 print(datetime.datetime.now().astimezone().isoformat(timespec='seconds'),msg,flush=True)
def allowed():
 if time.time()>=stop or P('STOP').exists():event('Stopping at requested boundary');sys.exit(0)
 if __import__('shutil').disk_usage('.').free<50*1024**3:raise RuntimeError('disk space below 50 GiB')
def invoke(name,*cmd):
 allowed();cmd=[str(x) for x in cmd];event(name+' '+shlex.join(cmd))
 with open('logs/'+name+'.log','a') as log:
  print(datetime.datetime.now(),shlex.join(cmd),file=log,flush=True)
  subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=10800)
def summary():
 try:invoke('summary','python','summarize.py')
 except subprocess.CalledProcessError:event('Report failed, see logs/summary.log')
def evaluate(run,splits):
 missing=[s for s in splits if not P(run+'.'+s+'.metrics.json').exists()]
 if missing:invoke('eval_'+P(run).name,'python','battery.py',run,*missing)
def fit(arm,seed):
 run=f'runs/{arm}_s{seed}';d=P(run)
 if not (d/'recipe.json').exists():
  invoke('train_'+d.name,'python','fit.py','--ds','nltrain','--out',run,'--ad','runs/anchor','--file',f'runs/select{seed}/{arm}.json','--epochs',plan['epochs'],'--lr',plan['lr'],'--seed',seed,'--bs',plan['bs'])
 return run
def main():
 lock=open('runs/worker.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 while subprocess.run(['tmux','has-session','-t','=verifier_common'],capture_output=True).returncode==0:
  allowed();time.sleep(30)
 if not P('runs/anchor/recipe.json').exists() or sum(x.endswith(b'\n') for x in open('runs/pool.jsonl','rb'))!=12288:
  invoke('common','bash','common.sh')
 invoke('audit','python','check.py')
 for seed in seeds:
  dest='runs/select'+str(seed)
  if not P(dest+'/summary.json').exists():invoke('select'+str(seed),'python','select_pool.py','--out',dest,'--expected',1536,'--seed',seed)
  stats=json.load(open(dest+'/summary.json'))
  if stats['counts']['accepted']<300:raise RuntimeError('insufficient coverage')
 summary();evaluate('runs/anchor',['nldev'])
 for arm in arms:
  evaluate(fit(arm,seeds[0]),['nldev']);summary()
 if not P('runs/freeze.json').exists():
  vals={a:json.load(open(f'runs/{a}_s{seeds[0]}.nldev.metrics.json'))['mean'] for a in arms}
  delta={k:vals['active4'][k]-vals['verdict'][k] for k in ['rule_f1','correct','reuse']}
  passed=delta['rule_f1']>=.02 and delta['correct']>=-.02
  manifest={p:hashlib.sha256(P(p).read_bytes()).hexdigest() for p in ['logic.py','score.py','fit.py','generate.py','select_pool.py','battery.py','plan.json','protocol.md','runs/pool.jsonl']}
  P('runs/freeze.json').write_text(json.dumps(dict(plan=plan,dev=vals,delta=delta,passed=passed,hashes=manifest,time=time.time()),indent=2))
  event('dev gate '+str(passed)+' '+str(delta))
  # If the ranking benefit does not carry through, measure the ceiling from perfect candidate selection.
  if not passed:
   evaluate(fit('best_cf',seeds[0]),['nldev']);summary()
 # Primary comparison fixed regardless of the development outcome. No test-based early stopping.
 evaluate('runs/anchor',plan['test'])
 for seed in seeds:
  for arm in arms:
   run=fit(arm,seed);evaluate(run,['nldev']+plan['test']);summary()
 event('Fixed experiment complete');P('runs/finished').write_text(str(time.time()));summary()
if __name__=='__main__':main()
