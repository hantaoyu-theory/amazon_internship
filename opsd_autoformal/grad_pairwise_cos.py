#!/usr/bin/env python3
"""
PAIRWISE GRADIENT COSINE across training — reference-free.

At each of the 8 checkpoints (steps 50..400) for the 1.7B<-4B cell, the three methods (direct/ladder/opsd)
each have a TRAINED adapter (their own θ_step). We compute each method's TRAINING gradient at ITS OWN
checkpoint state, on ITS OWN trajectory + the shared frozen 4B+gold teacher-forward (exactly the gradient
that method's training saw at that step), then report the 3 pairwise cosine similarities:
    direct<->ladder , direct<->opsd , ladder<->opsd
averaged over a sample of problems. No "correct/reference" gradient needed — this asks purely: do the three
methods want to move the weights in the same direction, and how does that agreement evolve over training?

Gradient = ∂/∂θ of the per-token forward-KL to the teacher (β=0, temp 1.1), over the LoRA adapter params
(the trainable directions) — same objective for all three; only the trajectory differs.
NOTE ON COMPARABILITY: to make the 3 gradients live in the SAME parameter space, we evaluate all three at
the SAME weights each checkpoint? NO — each method is at its own θ_step (that's the honest 'gradient training
saw'). The LoRA param LAYOUT is identical (r64/a128, same targets, same base), so the flattened gradient
vectors are dimension-aligned and cosine is well-defined. We report cos of the ADAPTER-param grads.
"""
import os, json, argparse, random, itertools
os.environ.setdefault("HF_HOME", "/opt/dlami/nvme/hf"); os.environ.setdefault("BARE_STMT", "1")
os.environ.setdefault("OMP_NUM_THREADS", "8")
import torch, torch.nn.functional as F
torch.set_num_threads(8)   # the CPU-side grad concat/cosine was spawning 400+ threads and thrashing
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

SYSTEM_NOTE = (
    "You translate a natural-language logical-reasoning problem into first-order logic (FOL). "
    "Output ONE ```fol``` block: one formula per premise, then a final line `⊢ conclusion`. "
    "Use ∀ ∃ ∧ ∨ ¬ → ↔ ⊕, predicates like likes(Alice, Bob). Do NOT decide truth; just translate.")
def _student_text(ctx, q):
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")
def _teacher_text_tier3(ctx, q, gp, gc):
    gold = "\n".join(gp) + f"\n⊢ {gc}"
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            f"(For your private verification only — a known-correct FOL formalization is:\n```fol\n{gold}\n```\n)\n\n"
            "Now FORMALIZE the problem yourself, reasoning as a genuine derivation FROM THE NATURAL LANGUAGE — "
            "identify entities, predicates, quantifiers, connectives — as if you had NOT been shown the answer. "
            "Your reasoning must NOT mention 'the reference'/'the answer'/that you were shown anything. Then output the final ```fol``` block.")

AB="results/ab_opsd"; STU="Qwen/Qwen3-1.7B"; TEA="Qwen/Qwen3-4B"; TEMP=1.1
CK="/opt/dlami/nvme/ckpt_ladder"
METH = {
  "direct": dict(adir=f"{CK}/ckpt_softkl_direct_4b_17b",  traj=f"{AB}/ladder_author_4b_gold.jsonl"),
  "ladder": dict(adir=f"{CK}/ckpt_softkl_ladder_4b_17b",  traj=f"{AB}/traj_bare_ladder4b_gold_17b.jsonl"),
  "opsd":   dict(adir=f"{CK}/ckpt_opsd_1.7bstu_gold_teacher4b", traj=f"{AB}/traj_bare_baseroll_17b.jsonl"),
}
STEPS=[50,100,150,200,250,300,350,400]

def load(fn):
    d={}
    for l in open(fn):
        r=json.loads(l)
        if r.get("full_text"): d[(r["ctx"],r["q"])]=r
    return d

def build(tok,r):
    sp=tok.apply_chat_template([{"role":"user","content":_student_text(r["ctx"],r["q"])}],tokenize=False,add_generation_prompt=True,enable_thinking=True)
    gp=r["gold_fol_premises"]; gp=eval(gp) if isinstance(gp,str) else gp
    tp=tok.apply_chat_template([{"role":"user","content":_teacher_text_tier3(r["ctx"],r["q"],gp,r["gold_fol_conclusion"])}],tokenize=False,add_generation_prompt=True,enable_thinking=True)
    return (tok(sp,add_special_tokens=False)["input_ids"],
            tok(tp,add_special_tokens=False)["input_ids"],
            tok(r["full_text"],add_special_tokens=False,truncation=True,max_length=8192)["input_ids"])

def method_grad(model, teacher, tok, r, dev, tdev):
    """∂/∂θ of per-token forward-KL(teacher||student) on this row's trajectory, over ADAPTER (lora) params.
       Returns a dict name->flat grad so pairs align by-name across methods (same layout)."""
    sp,tp,comp=build(tok,r)
    if len(comp)<2: return None
    model.zero_grad(set_to_none=True)
    s_in=torch.tensor(sp+comp,device=dev).unsqueeze(0)
    s_logits=model(s_in).logits[0,len(sp)-1:-1,:].float()
    with torch.no_grad():
        t_in=torch.tensor(tp+comp,device=tdev).unsqueeze(0)
        t_logits=teacher(t_in).logits[0,len(tp)-1:-1,:].float().to(dev)
        t_pT=F.softmax(t_logits/TEMP,-1)
    s_lpT=F.log_softmax(s_logits/TEMP,-1)
    loss=-(t_pT*s_lpT).sum(-1).mean()
    loss.backward()
    # flatten LoRA grads by SORTED name (identical layout across methods) -> one GPU fp16 vector (~140MB)
    names = sorted(n for n,p in model.named_parameters() if p.grad is not None and "lora_" in n)
    gd = {n:p.grad for n,p in model.named_parameters() if p.grad is not None and "lora_" in n}
    v = torch.cat([gd[n].detach().flatten() for n in names]).half()
    model.zero_grad(set_to_none=True)
    return v

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--n",type=int,default=60)
    ap.add_argument("--out",default="results/grad_pairwise_cos_1.7b_4b.json"); a=ap.parse_args()
    dev="cuda:0"; tdev="cuda:1"
    tok=AutoTokenizer.from_pretrained(STU)
    print("[pair] loading frozen 4B teacher on cuda:1 ...")
    teacher=AutoModelForCausalLM.from_pretrained(TEA,torch_dtype=torch.bfloat16).to(tdev).eval()
    for p in teacher.parameters(): p.requires_grad_(False)
    data={m:load(METH[m]["traj"]) for m in METH}
    common=set(data["direct"])&set(data["ladder"])&set(data["opsd"])
    keys=sorted(common); random.seed(0); random.shuffle(keys); keys=keys[:a.n]
    print(f"[pair] {len(keys)} common problems")

    pairs=list(itertools.combinations(METH,2))   # (direct,ladder),(direct,opsd),(ladder,opsd)
    result={}
    for step in STEPS:
        # load base + each method's adapter at this step ON SEPARATE loads (one model at a time to save mem)
        grads={m:[] for m in METH}
        for m in METH:
            adir=f"{METH[m]['adir']}/checkpoint-{step}"
            base=AutoModelForCausalLM.from_pretrained(STU,torch_dtype=torch.bfloat16).to(dev)
            model=PeftModel.from_pretrained(base,adir).to(dev)
            for n,p in model.named_parameters(): p.requires_grad_("lora_" in n)
            model.gradient_checkpointing_enable()
            for k in keys:
                g=method_grad(model,teacher,tok,data[m][k],dev,tdev)   # GPU fp16 vector (~140MB) or None
                grads[m].append(g)
            del model, base; torch.cuda.empty_cache()
        # per-problem pairwise cosine on GPU (fp32 accumulate), averaged
        cos={f"{x}_{y}":[] for x,y in pairs}
        for i in range(len(keys)):
            for x,y in pairs:
                gx,gy=grads[x][i],grads[y][i]
                if gx is None or gy is None: continue
                cos[f"{x}_{y}"].append(F.cosine_similarity(gx.float(),gy.float(),dim=0).item())
        del grads; torch.cuda.empty_cache()
        import statistics as S
        result[step]={k:(round(S.mean(v),4),round(S.pstdev(v),4),len(v)) for k,v in cos.items()}
        print(f"  step {step:>3}: "+"  ".join(f"{k}={result[step][k][0]:+.4f}±{result[step][k][1]:.3f}" for k in cos))
        json.dump(result,open(a.out,"w"),indent=2)
    print(f"\n==== PAIRWISE GRADIENT COSINE (1.7B<-4B) over training ====")
    print(f"{'step':>5} {'direct~ladder':>14} {'direct~opsd':>13} {'ladder~opsd':>13}")
    for step in STEPS:
        r=result[step]
        print(f"{step:>5} {r['direct_ladder'][0]:>14.4f} {r['direct_opsd'][0]:>13.4f} {r['ladder_opsd'][0]:>13.4f}")
    print(f"wrote {a.out}")

if __name__=="__main__": main()
