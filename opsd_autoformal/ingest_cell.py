"""After a soft-SFT/opsd cell finishes: build the registry folder checkpoint/<config>/ with
  (1) checkpoints/       — all trained adapters (one subdir per step)
  (2) eval_rollouts/best_ckpt_rollouts.jsonl — the eval rollouts of the BEST checkpoint (for interpretability)
  (3) eval_scores.json   — stored answer_correct (canonical z3) for EVERY checkpoint + peak
  (4) stats.md, meta.json
Then push the folder to S3. Scorer = stored answer_correct (authoritative).
Usage: python ingest_cell.py --config qwen3_1.7b_proverqa_softsft_gold --tag sd_gold_1.7b --size 1.7b --obj softsft --priv gold
"""
import argparse, json, os, glob, shutil, subprocess, re, sys
os.environ.setdefault("FOL_PROVER", os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin", "vampire"))
REG="registry/qwen3_proverqa/checkpoint"
S3="s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_proverqa/checkpoint"
def now(): return subprocess.run(["date","-u","+%Y-%m-%dT%H:%M:%SZ"],capture_output=True,text=True).stdout.strip()

def main():
    ap=argparse.ArgumentParser()
    for f in ["config","tag","size","obj","priv"]: ap.add_argument("--"+f,required=True)
    a=ap.parse_args()
    d=os.path.join(REG,a.config); os.makedirs(os.path.join(d,"checkpoints"),exist_ok=True); os.makedirs(os.path.join(d,"eval_rollouts"),exist_ok=True)
    # (3) eval scores per checkpoint (stored answer_correct)
    scores={}
    for f in glob.glob(f"results/eval_{a.tag}_s*.jsonl"):
        st=int(f.split("_s")[-1].split(".")[0])
        rows=[json.loads(l) for l in open(f) if l.strip()]
        scores[st]=round(100*sum(1 for x in rows if x.get("answer_correct"))/len(rows),1) if rows else None
    # committal-92 per checkpoint (if CF evals exist)
    committal={}
    for f in glob.glob(f"results/eval_cf_{a.tag}_s*.jsonl"):
        st=int(f.split("_s")[-1].split(".")[0])
        rows=[json.loads(l) for l in open(f) if l.strip()]
        # committal subset = gold_answer != Unknown (in the cf eval file itself)
        comm=[x for x in rows if x.get("gold_answer")!="Unknown"]
        committal[st]=round(100*sum(1 for x in comm if x.get("answer_correct"))/len(comm),1) if comm else None
    best_step=max(scores,key=lambda s:scores[s]) if scores else None
    peak=scores.get(best_step)
    # Vampire acc at EVERY checkpoint (fail-safe: skip if binary/parse fails). z3 is scores[]; this is the vampire twin.
    vampire_per_step={}
    try:
        _core=os.path.join(os.path.dirname(os.path.abspath(__file__)),"core"); sys.path.insert(0,_core)
        from verify import extract_fol
        from fol_to_tptp import verdict_e
        for f in glob.glob(f"results/eval_{a.tag}_s*.jsonl"):
            st=int(f.split("_s")[-1].split(".")[0])
            vrows=[json.loads(l) for l in open(f) if l.strip()]; vc=0
            for r in vrows:
                g=str(r.get("gold_answer")); prem,concl=extract_fol(r.get("full_text",""))
                vp="None"
                if concl is not None:
                    try: v,_=verdict_e(prem,concl,timeout=5.0); vp=str(v)
                    except Exception: vp="None"
                vc+=(vp==g)
            vampire_per_step[st]=round(100*vc/len(vrows),1) if vrows else None
    except Exception as e:
        print(f"[ingest] per-step vampire rescoring skipped ({e})")
    vampire_acc=vampire_per_step.get(best_step) if best_step is not None else None
    json.dump({"acc_per_step":scores,"vampire_per_step":vampire_per_step,"committal_per_step":committal,
               "best_step":best_step,"acc_peak":peak,"vampire_acc":vampire_acc,
               "vampire_note":"Vampire 4.9 per-checkpoint; vampire_acc=value at z3-best-step" if vampire_per_step else None,
               "scorer":"stored answer_correct (canonical z3) + per-step Vampire 4.9","statted_at":now()},
              open(os.path.join(d,"eval_scores.json"),"w"),indent=2)
    # (2) rollouts -> eval_rollouts/  (for interpretability). Store the uniform all-step series for BOTH
    # test and CF; the best step is recorded in meta/eval_scores (no redundant byte-copy under best_ckpt_).
    for f in glob.glob(f"results/eval_{a.tag}_s*.jsonl"): shutil.copy(f, os.path.join(d,"eval_rollouts"))
    for f in glob.glob(f"results/eval_cf_{a.tag}_s*.jsonl"): shutil.copy(f, os.path.join(d,"eval_rollouts"))
    # (1) all checkpoints (adapters only, not optimizer state)
    ck_src=f"checkpoints/{a.tag}"
    n_ck=0
    for step_dir in sorted(glob.glob(f"{ck_src}/checkpoint-*")):
        st=os.path.basename(step_dir).split("-")[1]
        dst=os.path.join(d,"checkpoints",f"checkpoint-{st}"); os.makedirs(dst,exist_ok=True)
        for wf in ["adapter_model.safetensors","adapter_config.json"]:
            s=os.path.join(step_dir,wf)
            if os.path.exists(s): shutil.copy(s,dst); 
        n_ck+=1
    # meta + stats
    policy={"softsft":"off","opsd":"on"}.get(a.obj,"none")
    meta={"name":a.config,"dataset":"proverqa","family":"qwen3","size":a.size,"objective":a.obj,"privilege":a.priv,
          "policy":policy,"status":"valid","ingested_at":now(),
          "recipe":{"steps":400,"save_steps":50,"jsd_clip":"1e9","beta":0,"temperature":1.1,"lr":"5e-6","lora_r":64,"gen_temp":0.7},
          "metrics":{"acc_peak":peak,"best_step":best_step,"acc_per_step":scores,"committal_per_step":committal},
          "artifacts":{"n_checkpoints":n_ck,"best_ckpt_test_rollouts":f"eval_{a.tag}_s{best_step}.jsonl",
                       "best_ckpt_cf_rollouts":f"eval_cf_{a.tag}_s{best_step}.jsonl"}}
    json.dump(meta,open(os.path.join(d,"meta.json"),"w"),indent=2)
    md=f"# {a.config}  [valid]\n\n**config:** qwen3 {a.size} · proverqa · {a.obj} · {a.priv}\n**recipe:** 400 steps, save-50 (8 ckpts), soft-KL jsd-clip 1e9, temp 1.1, lr 5e-6, LoRA r64\n\n## eval (stored answer_correct, canonical z3)\n- **acc_peak = {peak}% @ step {best_step}**\n- **vampire_acc = {vampire_acc}%** (peak) · z3 per-step: {scores} · vampire per-step: {vampire_per_step}\n- committal-92 per-step: {committal}\n\n## artifacts\n- checkpoints/: {n_ck} adapter checkpoints\n- eval_rollouts/: all-step test evals (eval_{a.tag}_s*.jsonl) + CF evals (eval_cf_{a.tag}_s*.jsonl); best step = s{best_step}\n- eval_scores.json\n"
    open(os.path.join(d,"stats.md"),"w").write(md)
    # remove .keep, push. --delete makes S3 a MIRROR of the local folder: stale files (renamed/removed
    # rollouts, old best_ckpt copies, the init .keep) are purged automatically — no garbage, no duplicates.
    if os.path.exists(os.path.join(d,".keep")): os.remove(os.path.join(d,".keep"))
    r=subprocess.run(["aws","s3","sync",d+"/",f"{S3}/{a.config}/","--region","eu-south-1","--delete"],capture_output=True,text=True)
    if r.returncode!=0:
        print(f"!!! S3 SYNC FAILED for {a.config} rc={r.returncode}: {r.stderr.strip()[-500:]}")
    else:
        # verify the checkpoints actually landed
        v=subprocess.run(["aws","s3","ls",f"{S3}/{a.config}/checkpoints/","--recursive","--region","eu-south-1"],capture_output=True,text=True)
        n_s3=v.stdout.count("adapter_model.safetensors")
        flag="" if n_s3==n_ck else f"  !!! MISMATCH local={n_ck} s3={n_s3}"
        print(f"INGESTED {a.config}: acc_peak={peak}@{best_step}, {n_ck} ckpts, pushed to S3 (s3 ckpts={n_s3}){flag}")

if __name__=="__main__": main()
