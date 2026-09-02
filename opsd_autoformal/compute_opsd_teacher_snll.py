#!/usr/bin/env python3
"""
OPSD row of the (on-policyness, quality) surface — done RIGHT.
For OPSD the distilled trace = the student's OWN rollout, so STUDENT-surprise is degenerate (~const, author-
independent). The informative 'distance' is how surprised the SCORER (teacher = author + gold, tier-3) is at
those rollouts — this carries the OPSD learning signal and IS author-dependent.

  opsd_s_nll[A] = mean per-token NLL of the base-1.7B rollout tokens, under teacher_A conditioned on GOLD
                  (tier-3 teacher prompt), teacher-forced. Bigger/stronger teacher => more surprised.

Trace quality for OPSD = the teacher's gold-conditioned trace quality (teacher is author+gold, shared with
ladder) — reported separately from this script (it's the author gold-trace z3 acc, already known).
"""
import os, json, argparse, math
os.environ.setdefault("HF_HOME","/opt/dlami/nvme/hf"); os.environ.setdefault("BARE_STMT","1")
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM_NOTE=("You translate a natural-language logical-reasoning problem into first-order logic (FOL). "
 "Output ONE ```fol``` block: one formula per premise, then a final line `⊢ conclusion`. "
 "Use ∀ ∃ ∧ ∨ ¬ → ↔ ⊕, predicates like likes(Alice, Bob). Do NOT decide truth; just translate.")
def teacher_text_tier3(ctx,q,gp,gc):
    gold="\n".join(gp)+f"\n⊢ {gc}"
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            f"(For your private verification only — a known-correct FOL formalization is:\n```fol\n{gold}\n```\n)\n\n"
            "Now FORMALIZE the problem yourself, reasoning as a genuine derivation FROM THE NATURAL LANGUAGE — "
            "identify entities, predicates, quantifiers, connectives — as if you had NOT been shown the answer. "
            "Your reasoning must NOT mention 'the reference'/'the answer'/that you were shown anything. Then output the final ```fol``` block.")

AB="results/ab_opsd"
ROLL=f"{AB}/traj_bare_baseroll_17b.jsonl"   # the base-1.7B on-policy rollouts (OPSD trace at init)
TEACH={"1.7b":"Qwen/Qwen3-1.7B","4b":"Qwen/Qwen3-4B","8b":"Qwen/Qwen3-8B","14b":"Qwen/Qwen3-14B","32b":"Qwen/Qwen3-32B"}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--authors",default="1.7b,4b,8b,14b,32b")
    ap.add_argument("--n",type=int,default=200); ap.add_argument("--out",default="results/opsd_teacher_snll.json"); a=ap.parse_args()
    tok=AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
    rows=[json.loads(l) for l in open(ROLL)][:a.n]
    out={}
    if os.path.exists(a.out):
        try: out=json.load(open(a.out))
        except: out={}
    for A in a.authors.split(","):
        mp=TEACH[A]; print(f"[opsd-tnll] loading teacher {A} = {mp}")
        kw=dict(torch_dtype=torch.bfloat16)
        if A=="32b": kw["device_map"]="auto"
        m=AutoModelForCausalLM.from_pretrained(mp,**kw)
        if A!="32b": m=m.to("cuda:0")
        m.eval()
        for p in m.parameters(): p.requires_grad_(False)
        idev = next(iter(m.hf_device_map.values())) if (A=="32b" and hasattr(m,"hf_device_map")) else "cuda:0"
        nlls=[]
        for r in rows:
            gp=r["gold_fol_premises"]; gp=eval(gp) if isinstance(gp,str) else gp
            tp=tok(tok.apply_chat_template([{"role":"user","content":teacher_text_tier3(r["ctx"],r["q"],gp,r["gold_fol_conclusion"])}],
                   tokenize=False,add_generation_prompt=True,enable_thinking=True),add_special_tokens=False)["input_ids"]
            comp=tok(r["full_text"],add_special_tokens=False,truncation=True,max_length=8192)["input_ids"]
            if len(comp)<2: continue
            with torch.no_grad():
                ids=torch.tensor(tp+comp,device=idev).unsqueeze(0)
                lg=m(ids).logits[0,len(tp)-1:-1,:].float()
                lp=F.log_softmax(lg,-1)
                t=torch.tensor(comp,device=lg.device)
                nll=(-lp.gather(-1,t.unsqueeze(-1)).squeeze(-1)).mean().item()
            nlls.append(nll)
            del ids, lg, lp, t; torch.cuda.empty_cache()   # avoid activation buildup over long no-grad forwards
        import statistics as S
        out[A]=dict(teacher=mp,n=len(nlls),teacher_s_nll=round(S.mean(nlls),4),
                    teacher_s_nll_std=round(S.pstdev(nlls),4),teacher_ppl=round(math.exp(S.mean(nlls)),3))
        print(f"  OPSD teacher={A}: teacher_s_nll={out[A]['teacher_s_nll']:.3f} ppl={out[A]['teacher_ppl']:.2f} (n={out[A]['n']})")
        json.dump(out,open(a.out,"w"),indent=2)
        del m; torch.cuda.empty_cache()
    print(f"wrote {a.out}")

if __name__=="__main__": main()
