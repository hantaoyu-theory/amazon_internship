"""Epistemic-suppression diagnostic for the LADDER family (setting X + reinforce + self-author).
Prior work (VhCJItwQHn et al.): privileged-SD failure = collapse of hedge/deliberation tokens
(wait/hmm/maybe...) ~86->~<10 per-1k during training. We measure hedge density per-1k-tok INSIDE the
<think> block, across each variant's checkpoint sweep, to test whether ladder/ladderR/selfR suppress
hedging (=prior-work failure mode) or not (=absorbable privilege avoids it)."""
import json,glob,re,sys
# hedge lexicon (deliberation/uncertainty markers) — matched case-insensitive as whole words
HEDGES = ["wait","hmm","hold on","actually","let me reconsider","reconsider","maybe","perhaps",
          "possibly","i think","not sure","on second thought","alternatively","but wait","hold on",
          "let me check","let me re-examine","re-examine","double-check","or is it","wait,","hmm,"]
HEDGE_RE = re.compile(r"\b(" + "|".join(re.escape(h) for h in sorted(set(HEDGES),key=len,reverse=True)) + r")\b", re.I)

def think_text(ft):
    # extract the <think>...</think> region (the reasoning); fall back to text before ```fol
    m = re.search(r"<think>(.*?)</think>", ft, re.S)
    if m: return m.group(1)
    i = ft.find("```fol")
    return ft[:i] if i>0 else ft

def hedge_density(fn):
    rows=[json.loads(l) for l in open(fn) if l.strip()]
    if len(rows)<250: return None
    tot_hedge=0; tot_tok=0; lens=[]
    for r in rows:
        t=think_text(r.get("full_text",""))
        toks=len(t.split())
        lens.append(toks)
        tot_tok+=toks
        tot_hedge+=len(HEDGE_RE.findall(t))
    return {"per1k": round(1000*tot_hedge/max(tot_tok,1),2), "mean_think_tok": round(sum(lens)/len(lens)), "n":len(rows)}

def step(fn): 
    m=re.search(r"_s(\d+)\.jsonl$",fn); return int(m.group(1)) if m else 0

def sweep(label, pat):
    files=sorted(glob.glob(pat), key=step)
    if not files: return
    print(f"\n{label}:")
    for fn in files:
        d=hedge_density(fn)
        if d: print(f"  s{step(fn):<4} hedge/1k={d['per1k']:<6} think_tok~{d['mean_think_tok']:<5} (n={d['n']})")

# each variant's sweep, per size
sweep("gold (opsd_rr) 1.7b", "results/eval_opsd_rr_1.7b_s*.jsonl")
sweep("ladder(+1) 1.7b<-4b", "results/eval_ladder_1.7b_from_4b_s*.jsonl")
sweep("ladderR(+1) 1.7b<-4b","results/eval_ladderR_1.7b_from_4b_s*.jsonl")
sweep("selfR(0) 1.7b<-1.7b",  "results/eval_ladderR_1.7b_from_1.7b_s*.jsonl")
sweep("ladderR(+1) 8b<-14b", "results/eval_ladderR_8b_from_14b_s*.jsonl")
sweep("selfR(0) 8b<-8b",      "results/eval_ladderR_8b_from_8b_s*.jsonl")
