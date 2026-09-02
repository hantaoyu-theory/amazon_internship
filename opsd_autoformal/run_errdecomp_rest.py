#!/usr/bin/env python3
"""Compute 6-type error decomposition (err6_all, %-of-all-2400, Vampire) for the cells needed to
complete the FULL 3-dataset x 4-teacher table: ProntoQA {1.7b,4b,8b,14b} + base-nodistill, and
ProverQA/ProofWriter {8b,14b}.  (ProverQA/PW {1.7b,4b} are reused from the existing verified table.)
Pulls each cell's PEAK in-domain rollout from its registry, runs err6_all per dataset, writes
/tmp/edfull/RESULT_<ds>.txt."""
import json, subprocess as sp, os
REG = "s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry"
DS = {
    "pronto":   ("qwen3_prontoqa_indomain",   "iclr_pronto", "data/prontoqa_test.json",      ["1.7b","4b","8b","14b"]),
    "proverqa": ("qwen3_proverqa_newprompt",  "iclr",        "data/proverqa_test.json",      ["8b","14b"]),
    "pw":       ("qwen3_proofwriter_indomain","iclr_pw",     "data/proofwriter_gold_test.json", ["8b","14b"]),
}
os.makedirs("/tmp/edfull", exist_ok=True)
def sh(c): return sp.run(c, shell=True, capture_output=True, text=True)
for ds,(reg,tag,test,Ts) in DS.items():
    cells={}
    if ds=="pronto" and os.path.exists("results/eval_pronto_base.jsonl"):
        cells["base nodistill  "]="results/eval_pronto_base.jsonl"
    for T in Ts:
        for priv in ("base","gold"):
            for m in ("sft","opd"):
                cell=f"qwen3_1.7b_seeing_{T}_{priv}_{m}"
                r=sh(f"aws s3 cp {REG}/{reg}/checkpoint/{cell}/soft/seed1/stats.json - --region eu-south-1 2>/dev/null")
                try: ps=json.loads(r.stdout)["peak_step"]
                except Exception: print(f"  [{ds}] {cell}: no stats/peak", flush=True); continue
                dst=f"/tmp/edfull/{ds}_{T}_{priv}_{m}.jsonl"
                if not os.path.exists(dst):
                    sh(f"aws s3 cp {REG}/{reg}/checkpoint/{cell}/soft/seed1/eval_rollouts/eval_{tag}_{priv}_{m}_{T}_s{ps}.jsonl {dst} --region eu-south-1 --only-show-errors 2>/dev/null")
                if os.path.exists(dst): cells[f"{T:<5}{priv:<5}{m}"]=dst
                else: print(f"  [{ds}] {cell} s{ps}: rollout MISSING", flush=True)
    if cells:
        r=sh(f"FOL_PROVER=./bin/vampire python3 err6_all.py '{json.dumps(cells)}' --test {test} --workers 12")
        open(f"/tmp/edfull/RESULT_{ds}.txt","w").write(r.stdout)
        print(f"===== {ds} =====\n{r.stdout}", flush=True)
print("ALL DONE", flush=True)
