#!/usr/bin/env python3
"""
GRADIENT INTERPRETABILITY — why does soft-KL LADDER beat soft-KL DIRECT and OPSD for 1.7B<-4B?

All three methods share the SAME teacher (frozen 4B + gold, tier-3) and the SAME per-token forward-KL
objective. They differ ONLY in which trajectory tau the loss is evaluated on:
  direct : the 4B author's OWN gold trace tokens         (off-policy, OFF the student's support, high-quality)
  ladder : the 1.7B re-derivation seeing the 4B reference (off-policy, ON the student's support, high-quality)
  opsd   : the base-1.7B FREE rollout tokens              (on-policy,  ON the student's support, LOWER-quality)

At INIT (base 1.7B, no adapter) we measure — per token, over the completion — quantities that expose the
gradient's quality. The gradient of the forward-KL wrt the student is, per token t:
    g_t  =  sum_v ( p_student(v) - p_teacher(v) ) * ∇z_student(v)         [softmax-CE-with-soft-labels form]
so the PER-TOKEN LOSS  KL(teacher||student) and its size directly scale the update. What makes a gradient
"good" for a student that must generalize on its OWN distribution:

  1. ON-SUPPORT-NESS: student NLL / perplexity of the trajectory tokens. If the trajectory is off the student's
     support (direct = 4B tokens the 1.7B would never emit), the student assigns them low prob -> the update
     drags the model toward tokens it must relearn from scratch (wasteful, off-manifold). Ladder/OPSD tokens
     are self-generated -> high student prob -> the update is a small, on-manifold correction.
  2. TEACHER-STUDENT KL (the actual per-token loss): how much signal per token. Too small = nothing to learn
     (teacher agrees); too large = teacher wants something far away (on off-support tokens -> destructive).
  3. TEACHER CONFIDENCE / trajectory quality on the teacher's own terms: teacher NLL of the trajectory. Low =
     the teacher (4B+gold) endorses these tokens (high-quality target); high = teacher dislikes them.
  4. GRADIENT ALIGNMENT: cosine similarity between each method's actual parameter-gradient (LoRA params) and
     a REFERENCE "good" gradient. Reference = gradient of the student toward GOLD-CORRECT behavior. We proxy
     it by the gradient of plain CE toward the GOLD FOL tokens (what we ultimately want the student to output).
     Higher cosine => this method's update points more toward the gold objective per step.

Run: single-GPU, base Qwen3-1.7B (student) + frozen Qwen3-4B (teacher, gold-conditioned). ~a few hundred
problems sampled across the three matched trajectory files.
"""
import os, json, math, argparse, random
os.environ.setdefault("HF_HOME", "/opt/dlami/nvme/hf")
os.environ.setdefault("BARE_STMT", "1")
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# INLINED from opsd_core/proverqa_collator.py (non-OPSD_STYLE branch = what the soft-KL runs used) so we
# replicate training's student/teacher prompts byte-for-byte WITHOUT the collator's heavy import chain.
SYSTEM_NOTE = (
    "You translate a natural-language logical-reasoning problem into first-order logic (FOL). "
    "Output ONE ```fol``` block: one formula per premise, then a final line `⊢ conclusion`. "
    "Use ∀ ∃ ∧ ∨ ¬ → ↔ ⊕, predicates like likes(Alice, Bob). Do NOT decide truth; just translate."
)
def _student_text(ctx, q):
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")
def _teacher_text_tier3(ctx, q, gold_prem, gold_concl):
    gold = "\n".join(gold_prem) + f"\n⊢ {gold_concl}"
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            f"(For your private verification only — a known-correct FOL formalization is:\n"
            f"```fol\n{gold}\n```\n)\n\n"
            "Now FORMALIZE the problem yourself, reasoning as a genuine derivation FROM THE NATURAL "
            "LANGUAGE — identify entities, predicates, quantifiers, connectives — as if you had NOT "
            "been shown the answer. Your reasoning must NOT mention 'the reference'/'the answer'/that "
            "you were shown anything. Then output the final ```fol``` block.")

AB = "results/ab_opsd"
STU = "Qwen/Qwen3-1.7B"; TEA = "Qwen/Qwen3-4B"
SRC = {  # method -> trajectory file (the token source; teacher & objective identical across all three)
    "direct": f"{AB}/ladder_author_4b_gold.jsonl",      # 4B author gold tokens (off-support, hi-Q)
    "ladder": f"{AB}/traj_bare_ladder4b_gold_17b.jsonl", # 1.7B re-derivation seeing 4B (on-support, hi-Q)
    "opsd":   f"{AB}/traj_bare_baseroll_17b.jsonl",       # base-1.7B free rollout (on-support, lo-Q)
}

def load(fn):
    d = {}
    for l in open(fn):
        r = json.loads(l)
        if r.get("full_text"): d[(r["ctx"], r["q"])] = r
    return d

def build(tok, r, thinking=True):
    """Return (student_prompt_ids, teacher_prompt_ids, completion_ids) exactly as the collator would."""
    s = _student_text(r["ctx"], r["q"])
    t = _teacher_text_tier3(r["ctx"], r["q"], r["gold_fol_premises"], r["gold_fol_conclusion"])
    sp = tok.apply_chat_template([{"role": "user", "content": s}], tokenize=False,
                                 add_generation_prompt=True, enable_thinking=thinking)
    tp = tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False,
                                 add_generation_prompt=True, enable_thinking=thinking)
    sp_ids = tok(sp, add_special_tokens=False)["input_ids"]
    tp_ids = tok(tp, add_special_tokens=False)["input_ids"]
    comp_ids = tok(r["full_text"], add_special_tokens=False, truncation=True, max_length=8192)["input_ids"]
    return sp_ids, tp_ids, comp_ids

@torch.no_grad()
def per_token_stats(student, teacher, tok, sp_ids, tp_ids, comp_ids, dev, tdev, temperature=1.1):
    """student NLL, teacher NLL, per-token forward-KL(teacher||student) over the completion tokens."""
    comp = torch.tensor(comp_ids, device=dev)
    # student forward on [student_prompt ++ completion]  (student on dev)
    s_in = torch.tensor(sp_ids + comp_ids, device=dev).unsqueeze(0)
    s_logits = student(s_in).logits[0, len(sp_ids)-1:-1, :].float()   # [T, V] predicting completion tokens
    # teacher forward on [teacher_prompt ++ completion]  (teacher on tdev; bring logits back to dev)
    t_in = torch.tensor(tp_ids + comp_ids, device=tdev).unsqueeze(0)
    t_logits = teacher(t_in).logits[0, len(tp_ids)-1:-1, :].float().to(dev)   # [T, V]
    T = comp.shape[0]
    s_lp = F.log_softmax(s_logits, -1); t_lp = F.log_softmax(t_logits, -1)
    # NLLs of the actual trajectory tokens
    s_nll = -s_lp.gather(-1, comp.unsqueeze(-1)).squeeze(-1)          # [T]
    t_nll = -t_lp.gather(-1, comp.unsqueeze(-1)).squeeze(-1)
    # per-token forward-KL(teacher||student) with temperature (matches training loss)
    s_lpT = F.log_softmax(s_logits/temperature, -1); t_pT = F.softmax(t_logits/temperature, -1)
    kl = (t_pT * (F.log_softmax(t_logits/temperature,-1) - s_lpT)).sum(-1)   # [T]
    return dict(T=T, s_nll=s_nll.mean().item(), t_nll=t_nll.mean().item(),
                kl=kl.mean().item(), s_ppl=math.exp(min(20, s_nll.mean().item())))

def grad_vec(student, tok, sp_ids, tp_ids, comp_ids, dev, teacher=None, tdev=None, mode="kl", temperature=1.1):
    """Return the flattened gradient wrt LoRA-ish params. mode='kl' = forward-KL to teacher (the 3 methods);
       mode='ce_gold' = plain CE to the completion tokens (reference 'good' direction toward gold)."""
    student.zero_grad(set_to_none=True)
    s_in = torch.tensor(sp_ids + comp_ids, device=dev).unsqueeze(0)
    s_logits = student(s_in).logits[0, len(sp_ids)-1:-1, :].float()
    comp = torch.tensor(comp_ids, device=dev)
    if mode == "ce_gold":
        loss = F.cross_entropy(s_logits, comp)
    else:
        with torch.no_grad():
            t_in = torch.tensor(tp_ids + comp_ids, device=tdev).unsqueeze(0)
            t_logits = teacher(t_in).logits[0, len(tp_ids)-1:-1, :].float().to(dev)
            t_pT = F.softmax(t_logits/temperature, -1)
        s_lpT = F.log_softmax(s_logits/temperature, -1)
        loss = -(t_pT * s_lpT).sum(-1).mean()          # forward-KL up to a teacher-entropy const (same grad)
    loss.backward()
    gs = [p.grad.detach().flatten() for n,p in student.named_parameters()
          if p.grad is not None and any(k in n for k in ("q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"))]
    g = torch.cat(gs); student.zero_grad(set_to_none=True)
    return g

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--out", default="results/grad_analysis_1.7b_4b.json")
    args = ap.parse_args()
    dev = "cuda:0"
    tok = AutoTokenizer.from_pretrained(STU)
    print("[grad] loading student (base 1.7B, requires_grad on proj weights) + teacher (frozen 4B) ...")
    student = AutoModelForCausalLM.from_pretrained(STU, torch_dtype=torch.bfloat16).to(dev)
    teacher = AutoModelForCausalLM.from_pretrained(TEA, torch_dtype=torch.bfloat16).to("cuda:1").eval()
    for p in teacher.parameters(): p.requires_grad_(False)
    # only proj weights carry grad (LoRA target modules) — everything else frozen so grad_vec is cheap
    for n,p in student.named_parameters():
        p.requires_grad_(any(k in n for k in ("q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj")))
    student.gradient_checkpointing_enable()

    data = {m: load(fn) for m, fn in SRC.items()}
    common = set(data["direct"]) & set(data["ladder"]) & set(data["opsd"])
    keys = sorted(common); random.seed(0); random.shuffle(keys); keys = keys[:args.n]
    print(f"[grad] {len(keys)} common problems across all 3 trajectory sources")

    agg = {m: {"s_nll": [], "t_nll": [], "kl": [], "s_ppl": [], "T": [], "cos_gold": [], "gnorm": []} for m in SRC}
    teacher_dev = "cuda:1"
    for i, k in enumerate(keys):
        # reference "good" gradient = CE toward GOLD FOL tokens (what we want the student to output).
        # Build a gold-completion string from gold_fol for this problem.
        r0 = data["direct"][k]
        gold_txt = "```fol\n" + "\n".join(eval(r0["gold_fol_premises"]) if isinstance(r0["gold_fol_premises"], str) else r0["gold_fol_premises"]) + f"\n⊢ {r0['gold_fol_conclusion']}\n```"
        sp0, _, _ = build(tok, r0)
        gold_ids = tok(gold_txt, add_special_tokens=False)["input_ids"]
        g_ref = grad_vec(student, tok, sp0, sp0, gold_ids, dev, mode="ce_gold")
        for m in SRC:
            r = data[m][k]
            sp_ids, tp_ids, comp_ids = build(tok, r)
            if len(comp_ids) < 2: continue
            st = per_token_stats(student, teacher, tok, sp_ids, tp_ids, comp_ids, dev, teacher_dev)
            # gradient of THIS method (forward-KL to teacher on THIS trajectory)
            g = grad_vec(student, tok, sp_ids, tp_ids, comp_ids, dev, teacher=teacher, tdev=teacher_dev, mode="kl")
            cos = F.cosine_similarity(g.float(), g_ref.float(), dim=0).item()
            for key in ("s_nll","t_nll","kl","s_ppl","T"): agg[m][key].append(st[key])
            agg[m]["cos_gold"].append(cos); agg[m]["gnorm"].append(g.norm().item())
        if (i+1) % 20 == 0: print(f"  [{i+1}/{len(keys)}] done")

    import statistics as S
    summary = {}
    for m in SRC:
        summary[m] = {k: round(S.mean(v), 4) for k, v in agg[m].items() if v}
        summary[m]["cos_gold_std"] = round(S.pstdev(agg[m]["cos_gold"]), 4) if agg[m]["cos_gold"] else None
    json.dump({"n": len(keys), "summary": summary}, open(args.out, "w"), indent=2)
    print("\n==== GRADIENT ANALYSIS (1.7B student <- 4B teacher, at init) ====")
    hdr = f"{'method':<8} {'s_nll':>7} {'s_ppl':>8} {'t_nll':>7} {'perTokKL':>9} {'cos->gold':>10} {'gnorm':>8} {'Tlen':>6}"
    print(hdr)
    for m in ("direct","ladder","opsd"):
        s = summary[m]
        print(f"{m:<8} {s['s_nll']:>7.3f} {s['s_ppl']:>8.2f} {s['t_nll']:>7.3f} {s['kl']:>9.4f} {s['cos_gold']:>10.4f} {s['gnorm']:>8.4f} {s['T']:>6.0f}")
    print(f"\nwrote {args.out}")

if __name__ == "__main__":
    main()
