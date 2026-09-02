#!/usr/bin/env python3
"""
Compute on-policyness (base-1.7B per-token NLL, s_nll) + trace quality (z3 answer_correct) for every
(mode, author) trace set in the 1.7B table. Produces the (on-policyness, quality) coordinate per cell for
the tradeoff-surface figure. Distillation acc is pulled separately from the registry.

on-policyness := mean over completion tokens of  -log p_base_1.7B(tok | student_prompt, prefix)
  (lower s_nll = higher likelihood = more ON-POLICY for the student about to be trained.)
Scored under the SAME student prompt the soft-KL/hard training used (collator _student_text), at temp 1.0.
"""
import os, json, argparse, math
os.environ.setdefault("HF_HOME","/opt/dlami/nvme/hf"); os.environ.setdefault("BARE_STMT","1")
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM_NOTE=("You translate a natural-language logical-reasoning problem into first-order logic (FOL). "
 "Output ONE ```fol``` block: one formula per premise, then a final line `⊢ conclusion`. "
 "Use ∀ ∃ ∧ ∨ ¬ → ↔ ⊕, predicates like likes(Alice, Bob). Do NOT decide truth; just translate.")
def student_text(ctx,q): return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
    "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")

AB="results/ab_opsd"; STU="Qwen/Qwen3-1.7B"
CELLS = {  # (mode, author) -> trace file
 ("direct","1.7b"):"traj_bare_gold8192_17b", ("direct","4b"):"ladder_author_4b_gold",
 ("direct","8b"):"ladder_author_8b_gold", ("direct","14b"):"ladder_author_14b_gold",
 ("direct","32b"):"ladder_author_32b_gold",
 ("ladder","1.7b"):"traj_bare_selfladder_17b", ("ladder","4b"):"traj_bare_ladder4b_gold_17b",
 ("ladder","8b"):"traj_bare_ladder8b_gold_17b", ("ladder","14b"):"traj_bare_ladder14b_gold_17b",
 ("ladder","32b"):"traj_bare_ladder32b_gold_1.7b",
 ("opsd","base"):"traj_bare_baseroll_17b",   # author-independent on-policy anchor
}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--n",type=int,default=200)
    ap.add_argument("--out",default="results/snll_quality_grid_1.7b.json"); a=ap.parse_args()
    dev="cuda:0"; tok=AutoTokenizer.from_pretrained(STU)
    print("[snll] loading base 1.7B (no grad)")
    m=AutoModelForCausalLM.from_pretrained(STU,torch_dtype=torch.bfloat16).to(dev).eval()
    for p in m.parameters(): p.requires_grad_(False)
    out={}
    for (mode,auth),stem in CELLS.items():
        fn=f"{AB}/{stem}.jsonl"
        if not os.path.exists(fn): print(f"  MISSING {fn}"); continue
        rows=[json.loads(l) for l in open(fn)][:a.n]
        nlls=[]; qs=[]; lens=[]
        for r in rows:
            qs.append(1 if str(r.get("answer_correct"))=="True" else 0)
            comp=tok(r["full_text"],add_special_tokens=False,truncation=True,max_length=8192)["input_ids"]
            if len(comp)<2: continue
            sp=tok(tok.apply_chat_template([{"role":"user","content":student_text(r["ctx"],r["q"])}],
                   tokenize=False,add_generation_prompt=True,enable_thinking=True),add_special_tokens=False)["input_ids"]
            with torch.no_grad():
                ids=torch.tensor(sp+comp,device=dev).unsqueeze(0)
                lg=m(ids).logits[0,len(sp)-1:-1,:].float()
                lp=F.log_softmax(lg,-1)
                t=torch.tensor(comp,device=dev)
                nll=(-lp.gather(-1,t.unsqueeze(-1)).squeeze(-1)).mean().item()
            nlls.append(nll); lens.append(len(comp))
        import statistics as S
        out[f"{mode}/{auth}"]=dict(mode=mode,author=auth,file=stem,n=len(nlls),
            s_nll=round(S.mean(nlls),4), s_nll_std=round(S.pstdev(nlls),4),
            ppl=round(math.exp(S.mean(nlls)),3), quality=round(100*S.mean(qs),1), mean_len=round(S.mean(lens),0))
        c=out[f"{mode}/{auth}"]; print(f"  {mode:<7} {auth:<5} s_nll={c['s_nll']:.3f} ppl={c['ppl']:.2f} quality={c['quality']:.1f}% (n={c['n']})")
    json.dump(out,open(a.out,"w"),indent=2); print(f"wrote {a.out}")

if __name__=="__main__": main()
