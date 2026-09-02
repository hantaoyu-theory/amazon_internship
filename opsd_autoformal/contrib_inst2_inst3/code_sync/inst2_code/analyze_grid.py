"""Full Tier-2 vs Tier-3 grid across sizes. For each (tier, size, method) report:
  raw  = best-timestep accuracy (greedy temp-0, 36864 cap)
  corr = truncation-corrected (accuracy among non-runaway outputs; runaways >30k score ~0 regardless)
  runaway = #/300 outputs that hit the repetition-loop pathology at the best-raw checkpoint
Base is shared across tiers (eval_base_<sz>_g)."""
import json, os, glob, sys
from transformers import AutoTokenizer

SIZES = ["1.7b", "4b", "8b", "14b"]
MODEL = {"1.7b": "Qwen/Qwen3-1.7B", "4b": "Qwen/Qwen3-4B", "8b": "Qwen/Qwen3-8B", "14b": "Qwen/Qwen3-14B"}
RUNAWAY = 30000
_tok = {}
def tk(sz):
    if sz not in _tok: _tok[sz] = AutoTokenizer.from_pretrained(MODEL[sz])
    return _tok[sz]

def stats(f, sz):
    r = [json.loads(l) for l in open(f)]
    n = len(r); c = sum(x["answer_correct"] for x in r)
    L = [len(tk(sz).encode(x.get("full_text", ""))) for x in r]
    run = sum(1 for t in L if t > RUNAWAY)
    fin = [x for x, t in zip(r, L) if t <= RUNAWAY]
    corr = (sum(x["answer_correct"] for x in fin) / len(fin) * 100) if fin else 0
    return c / n * 100, corr, run

def best(sz, pattern):
    fs = sorted(glob.glob(pattern), key=lambda p: int(p.split("_s")[-1].split(".")[0]))
    if not fs: return None
    scored = [(stats(f, sz), int(f.split("_s")[-1].split(".")[0])) for f in fs]
    (raw, corr, run), step = max(scored, key=lambda x: x[0][0])
    return raw, corr, run, step

def base_acc(sz):
    f = f"results/eval_base_{sz}_g.jsonl"
    return stats(f, sz)[0] if os.path.exists(f) else None

print("="*92)
print("FULL GRID — greedy temp-0, 36864 cap, n=300.  raw% (corr%, runaway/300 @best step)")
print("="*92)
hdr = f'{"":<12}{"base":>8}   {"SFT":>22}{"DPO":>22}{"OPSD":>22}'
for tier, pre in [("TIER 3", ""), ("TIER 2", "t2_")]:
    print(f"\n--- {tier} ---")
    print(hdr)
    for sz in SIZES:
        ba = base_acc(sz)
        if ba is None: continue
        cells = []
        for meth in ["sft", "dpo", "opsd"]:
            b = best(sz, f"results/eval_{pre}{meth}_{sz}_g_s*.jsonl")
            if b is None: cells.append(f'{"-":>22}'); continue
            raw, corr, run, step = b
            cells.append(f'{f"{raw:.1f}({corr:.0f},{run})@{step}":>22}')
        print(f'{sz:<12}{ba:>8.1f}   {cells[0]}{cells[1]}{cells[2]}')
print("\nlegend: raw=best-timestep acc | (corr=acc among non-runaway, run=#runaway/300) | @step")
print("runaway = output >30k tokens = repetition-loop pathology (scores ~0); high run => raw understates true ability")
