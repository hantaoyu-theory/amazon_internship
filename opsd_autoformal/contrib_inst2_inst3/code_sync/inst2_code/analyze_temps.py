"""Build the accuracy table at each temperature. For sampling temps (>0) average across seeds (mean±std)."""
import json, os, glob, statistics

TEMPS = [0.0, 0.3, 0.6, 1.0]
SIZES = ["1.7b", "4b", "8b", "14b"]
METHODS = ["sft", "dpo", "opsd"]

def acc(f):
    r = [json.loads(l) for l in open(f)]
    return sum(x["answer_correct"] for x in r) / len(r) * 100 if r else None

def cell_acc(tag, temp):
    fs = glob.glob(f"results/temps_{tag}_t{temp}_s*.jsonl")
    accs = [acc(f) for f in fs if acc(f) is not None]
    if not accs: return None
    m = statistics.mean(accs)
    s = statistics.pstdev(accs) if len(accs) > 1 else 0.0
    return m, s, len(accs)

def fmt(c):
    if c is None: return f'{"-":>11}'
    m, s, n = c
    return f'{m:5.1f}±{s:3.1f}' if n > 1 else f'{m:7.1f}  '

print("="*100)
print("ACCURACY vs TEMPERATURE  (best-greedy checkpoint per cell; sampling temps = mean±std over 2 seeds)")
print("="*100)
for tier, pre in [("BASE", ""), ("TIER 3", "t3_"), ("TIER 2", "t2_")]:
    print(f"\n### {tier} ###")
    header = f'{"cell":<14}' + "".join(f'{"t="+str(t):>12}' for t in TEMPS)
    print(header)
    if tier == "BASE":
        for sz in SIZES:
            row = f'{"base_"+sz:<14}'
            for t in TEMPS: row += f'{fmt(cell_acc("base_"+sz, t)):>12}'
            print(row)
    else:
        for sz in SIZES:
            if tier == "TIER 2" and sz == "14b": continue  # cancelled
            for meth in METHODS:
                tag = f"{pre}{meth}_{sz}"
                row = f'{meth+"_"+sz:<14}'
                has = False
                for t in TEMPS:
                    c = cell_acc(tag, t); row += f'{fmt(c):>12}'
                    has = has or c is not None
                if has: print(row)
print("\n(— = not yet evaluated. Greedy t=0.0 is deterministic, single value.)")
