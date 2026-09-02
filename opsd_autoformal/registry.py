"""RUN REGISTRY — single source of truth, one FOLDER per config.

Layout (local mirror of S3 registry/):
  registry/<name>/                       name = <family>_<size>_<dataset>_<objective>_<privilege>
    checkpoints/                          (adapter checkpoints, one subdir per step)
    eval_rollouts/                        (the eval_*.jsonl rollout files this run produced)
    stats.md                              (human-readable: config, provenance, metrics, status)
    meta.json                             (machine-readable mirror of stats)

Scoring rule: acc = stored `answer_correct` peak over steps (the eval's own canonical z3 score).
Do NOT re-derive with a different gold — that was the bug. `answer_correct` is authoritative.

Usage:
  python registry.py init  --name qwen3_8b_proverqa_soft_sft_gold --dataset proverqa --family qwen3 \
        --size 8b --objective soft_sft --privilege gold --policy off --instance inst3 \
        --train-script run_selfdistill_priv.sh --notes "off-policy soft-KL on gold-FOL self-trace"
  python registry.py ingest --name <name> --evals 'results/eval_sd_gold_8b_s*.jsonl' [--ckpts checkpoints/sd_gold_8b]
  python registry.py stat   --name <name>            # compute acc peak from eval_rollouts, write stats.md
  python registry.py list ; python registry.py push ; python registry.py pull
"""
import argparse, json, os, glob, shutil, subprocess, sys
BUCKET="s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry"
REGION="eu-south-1"
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)), "registry")

def _now(): return subprocess.run(["date","-u","+%Y-%m-%dT%H:%M:%SZ"],capture_output=True,text=True).stdout.strip()
def _dir(name): return os.path.join(ROOT, name)

def init(a):
    d=_dir(a.name)
    for sub in ["checkpoints","eval_rollouts"]: os.makedirs(os.path.join(d,sub), exist_ok=True)
    meta={"name":a.name,"dataset":a.dataset,"family":a.family,"size":a.size,
          "objective":a.objective,"privilege":a.privilege,"policy":a.policy,"instance":a.instance,
          "train_script":a.train_script,"notes":a.notes,"status":"valid",
          "created_at":_now(),"config":{"clip":a.clip,"steps":a.steps,"lr":a.lr,"temperature":a.temperature},
          "metrics":{}}
    json.dump(meta, open(os.path.join(d,"meta.json"),"w"), indent=2)
    _write_md(a.name)
    print(f"init {a.name}")

def ingest(a):
    d=_dir(a.name)
    if not os.path.isdir(d): sys.exit(f"init {a.name} first")
    ev=os.path.join(d,"eval_rollouts")
    cnt=0
    for f in glob.glob(a.evals):
        shutil.copy(f, ev); cnt+=1
    print(f"ingested {cnt} eval rollout files -> {ev}")
    if a.ckpts and os.path.isdir(a.ckpts):
        ck=os.path.join(d,"checkpoints")
        for step_dir in glob.glob(os.path.join(a.ckpts,"checkpoint-*")):
            dst=os.path.join(ck, os.path.basename(step_dir)); os.makedirs(dst, exist_ok=True)
            for wf in ["adapter_model.safetensors","adapter_config.json"]:
                s=os.path.join(step_dir,wf)
                if os.path.exists(s): shutil.copy(s,dst)
        print(f"ingested checkpoints -> {ck}")

def stat(a):
    d=_dir(a.name); meta=json.load(open(os.path.join(d,"meta.json")))
    files=sorted(glob.glob(os.path.join(d,"eval_rollouts","*.jsonl")))
    best=(-1,None,0)
    per_step={}
    for f in files:
        rows=[json.loads(l) for l in open(f) if l.strip()]
        n=len(rows); acc=round(100*sum(1 for r in rows if r.get("answer_correct"))/n,1) if n else 0
        step=os.path.basename(f).split("_s")[-1].split(".")[0]
        per_step[step]=acc
        if acc>best[0]: best=(acc,step,n)
    meta["metrics"]={"acc_peak":best[0],"acc_peak_step":best[1],"n":best[2],
                     "per_step":per_step,"scorer":"stored answer_correct (canonical z3)","statted_at":_now()}
    json.dump(meta, open(os.path.join(d,"meta.json"),"w"), indent=2)
    _write_md(a.name)
    print(f"{a.name}: acc_peak={best[0]}@{best[1]} (n={best[2]})")

def _write_md(name):
    d=_dir(name); meta=json.load(open(os.path.join(d,"meta.json")))
    m=meta.get("metrics",{})
    nck=len(glob.glob(os.path.join(d,"checkpoints","checkpoint-*")))
    nev=len(glob.glob(os.path.join(d,"eval_rollouts","*.jsonl")))
    md=f"""# {name}   [{meta['status']}]

**config:** {meta['family']} {meta['size']} · {meta['dataset']} · {meta['objective']} · privilege={meta['privilege']} · policy={meta['policy']}
**instance:** {meta['instance']} · **train_script:** {meta.get('train_script','')}
**hyperparams:** {meta.get('config',{})}
**notes:** {meta.get('notes','')}
**created:** {meta.get('created_at','')}

## metrics (scorer: {m.get('scorer','—')})
- **acc_peak = {m.get('acc_peak','—')}%** @ step {m.get('acc_peak_step','—')} (n={m.get('n','—')})
- per-step: {m.get('per_step','—')}

## artifacts
- checkpoints: {nck} steps in `checkpoints/`
- eval rollouts: {nev} files in `eval_rollouts/`
"""
    open(os.path.join(d,"stats.md"),"w").write(md)

def list_runs(a):
    for name in sorted(os.listdir(ROOT)) if os.path.isdir(ROOT) else []:
        mp=os.path.join(ROOT,name,"meta.json")
        if not os.path.exists(mp): continue
        meta=json.load(open(mp)); m=meta.get("metrics",{})
        print(f"  [{meta['status']:10}] {name:44} acc={m.get('acc_peak','—')}@{m.get('acc_peak_step','—')}  {meta.get('notes','')[:40]}")

def deprecate(a):
    mp=os.path.join(_dir(a.name),"meta.json"); meta=json.load(open(mp))
    meta["status"]="deprecated"; meta["deprecate_reason"]=a.reason
    json.dump(meta,open(mp,"w"),indent=2); _write_md(a.name); print(f"deprecated {a.name}")

def push(a): subprocess.run(["aws","s3","sync",ROOT+"/",BUCKET+"/","--region",REGION,"--exclude","*/checkpoints/*"] if a.no_ckpts else ["aws","s3","sync",ROOT+"/",BUCKET+"/","--region",REGION]); print("pushed")
def pull(a): os.makedirs(ROOT,exist_ok=True); subprocess.run(["aws","s3","sync",BUCKET+"/",ROOT+"/","--region",REGION]); print("pulled")

if __name__=="__main__":
    ap=argparse.ArgumentParser(); sub=ap.add_subparsers(dest="cmd",required=True)
    p=sub.add_parser("init")
    for f in ["name","dataset","family","size","objective","privilege","policy","instance"]: p.add_argument("--"+f,required=True)
    for f in ["train-script","notes","clip","steps","lr","temperature"]: p.add_argument("--"+f,default="")
    p.set_defaults(func=init)
    p=sub.add_parser("ingest"); p.add_argument("--name",required=True); p.add_argument("--evals",required=True); p.add_argument("--ckpts",default=""); p.set_defaults(func=ingest)
    p=sub.add_parser("stat"); p.add_argument("--name",required=True); p.set_defaults(func=stat)
    p=sub.add_parser("list"); p.set_defaults(func=list_runs)
    p=sub.add_parser("deprecate"); p.add_argument("--name",required=True); p.add_argument("--reason",required=True); p.set_defaults(func=deprecate)
    p=sub.add_parser("push"); p.add_argument("--no-ckpts",action="store_true"); p.set_defaults(func=push)
    p=sub.add_parser("pull"); p.set_defaults(func=pull)
    a=ap.parse_args(); a.func(a)
