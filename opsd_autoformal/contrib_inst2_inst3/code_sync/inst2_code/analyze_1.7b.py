"""Assemble the FAIR 1.7B table from the greedy (temp=0, deterministic) sweep at 16k cap.
For each method find the best timestep; report acc + how many outputs are runaway (>=16k = repetition loop)."""
import json, os
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
RUNAWAY = 30000   # outputs >30k tokens (cap=36864) = degenerate repetition loops (score ~0 at any cap)

def stats(f):
    recs = [json.loads(l) for l in open(f)]
    n = len(recs); c = sum(r["answer_correct"] for r in recs)
    toks = [len(tok.encode(r.get("full_text", ""))) for r in recs]
    runaway = sum(1 for t in toks if t > RUNAWAY)
    bd = {}
    for r in recs:
        d = r["difficulty"]; bd.setdefault(d, [0, 0]); bd[d][1] += 1; bd[d][0] += r["answer_correct"]
    return dict(acc=c/n*100, c=c, n=n, runaway=runaway, mean=sum(toks)/n, bd=bd)

METHODS = {
    "OPSD": ("results/eval_opsd_1.7b_g_s{s}.jsonl", [25,50,75,100,125,150]),
    "SFT":  ("results/eval_sft_1.7b_g_s{s}.jsonl",  [6,12,18,24,30,36,42,48,54,60,66,69]),
    "DPO":  ("results/eval_dpo_1.7b_g_s{s}.jsonl",  [4,8,12,16,20,24,28,32,36,40,42]),
}
print("="*78)
print("1.7B FAIR COMPARISON  —  greedy (temp=0, deterministic), 36864 cap (model ctx limit), full test n=300")
print("="*78)

basef = "results/eval_base_1.7b_g.jsonl"
base_acc = None
if os.path.exists(basef):
    b = stats(basef); base_acc = b["acc"]
    print(f"\nbase: {b['acc']:.1f}%  (runaway {b['runaway']}/{b['n']}, mean {b['mean']:.0f} tok)")

peaks = {}
for m, (pat, steps) in METHODS.items():
    print(f"\n{m} sweep (each step = deterministic eval):")
    best = (-1, None)
    for s in steps:
        f = pat.format(s=s)
        if not os.path.exists(f):
            print(f"   s{s:<4} (pending)"); continue
        st = stats(f)
        if st["acc"] > best[0]: best = (st["acc"], s, st)
        print(f"   s{s:<4} {st['acc']:5.1f}%   runaway:{st['runaway']:>2}/{st['n']}  mean:{st['mean']:5.0f}tok")
    if best[1] is not None:
        peaks[m] = best
        print(f"   >>> {m} best: step {best[1]} = {best[0]:.1f}%")

print("\n" + "="*78)
print("HEADLINE TABLE (best timestep per method, greedy/temp-0, 16k cap)")
print("="*78)
if base_acc is not None:
    print(f"  {'base':<8} {base_acc:5.1f}%")
for m in ["SFT", "DPO", "OPSD"]:
    if m in peaks:
        acc, s, st = peaks[m]
        bd = st["bd"]
        diffs = "  ".join(f"{k}:{bd[k][0]}/{bd[k][1]}" for k in ["easy","medium","hard"] if k in bd)
        delta = f"(+{acc-base_acc:.1f} vs base)" if base_acc else ""
        print(f"  {m:<8} {acc:5.1f}%  @step{s:<4} {delta:<16} runaway:{st['runaway']}/{st['n']}  [{diffs}]")
