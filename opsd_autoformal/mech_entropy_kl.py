#!/usr/bin/env python3
"""Section-2 mechanism probe: does the GOLD privileged context shift the teacher's distribution and
suppress its reasoning? Tests the 3-part hypothesis for WHY OPD-gold is bad.

Teacher-force a TEACHER (gold-context vs base-context) and the STUDENT over the student's own rollout r_S,
and measure per-token, split by region (reasoning = before ```fol ; fol = the block):
  H_teacher   entropy of the teacher's next-token dist  (LOW under gold => "reluctant to reason")
  H_student   entropy of the student's next-token dist
  KL          KL(teacher || student) = the OPD per-token training signal (HIGH under gold => "context shifts too far")

Run gold vs base context (same teacher) to isolate the CONTEXT effect. Prompts reuse the collator's
gold-teacher context (SYSTEM_NOTE + premises + statement + gold FOL) and its base variant (no gold).
"""
import json, sys, os, re, argparse, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM_NOTE = ("You translate a natural-language logical-reasoning problem into first-order logic (FOL). "
    "Output ONE ```fol``` block: one formula per premise, then a final line `⊢ conclusion`. "
    "Use ∀ ∃ ∧ ∨ ¬ → ↔ ⊕, predicates like likes(Alice, Bob). Do NOT decide truth; just translate.")

def base_ctx(ctx, q):
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            "Now FORMALIZE the problem yourself, reasoning as a genuine derivation FROM THE NATURAL "
            "LANGUAGE. Then output the final ```fol``` block.")

def gold_ctx(ctx, q, prem, concl):
    gold = "\n".join(prem) + f"\n⊢ {concl}"
    return (f"{SYSTEM_NOTE}\n\nPREMISES:\n{ctx}\n\nSTATEMENT to formalize: {q}\n\n"
            f"(For your private verification only — a known-correct FOL formalization is:\n```fol\n{gold}\n```\n)\n\n"
            "Now FORMALIZE the problem yourself, reasoning as a genuine derivation FROM THE NATURAL "
            "LANGUAGE. Then output the final ```fol``` block.")

@torch.no_grad()
def per_token(model, tok, prompt_text, completion_text, max_c=2048):
    p_ids = tok(prompt_text, return_tensors="pt").input_ids.to(model.device)
    c_ids = tok(completion_text, return_tensors="pt", add_special_tokens=False).input_ids[:, :max_c].to(model.device)
    ids = torch.cat([p_ids, c_ids], dim=1)
    logits = model(ids).logits[0].float()                 # [L, V]
    lp = torch.log_softmax(logits, dim=-1)
    # positions predicting the completion tokens: prompt_len-1 .. L-2
    s = p_ids.shape[1] - 1
    comp_lp = lp[s:s + c_ids.shape[1]]                    # [C, V]
    return comp_lp, c_ids[0]                               # logprobs per completion position, the token ids

def entropy(lp):  # lp [C,V]
    return -(lp.exp() * lp).sum(-1)                        # [C]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--context", required=True, choices=["gold", "base"])
    ap.add_argument("--student", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--rollouts", default="results/eval_base_1.7b_s0.jsonl")
    ap.add_argument("--test", default="data/proverqa_test.json")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--debug", type=int, default=0)
    a = ap.parse_args()
    T = json.load(open(a.test))
    recs = [json.loads(l) for l in open(a.rollouts)]
    S = max(1, len(recs) // len(T))
    tok = AutoTokenizer.from_pretrained(a.student)
    stu = AutoModelForCausalLM.from_pretrained(a.student, torch_dtype=torch.bfloat16, device_map="cuda:0").eval()
    tea = stu if a.teacher == a.student else AutoModelForCausalLM.from_pretrained(
        a.teacher, torch_dtype=torch.bfloat16, device_map="cuda:0").eval()

    agg = {r: dict(ht=0., hs=0., kl=0., n=0) for r in ("reason", "fol", "all")}
    used = 0
    for i, r in enumerate(recs):
        if used >= a.n:
            break
        g = T[i // S]
        comp = r["full_text"]
        if "```fol" not in comp:
            continue
        sp = base_ctx(g["ctx"], g["q"])
        tp = gold_ctx(g["ctx"], g["q"], g["gold_fol_premises"], g.get("gold_fol_conclusion", "") or "") if a.context == "gold" else base_ctx(g["ctx"], g["q"])
        sp_txt = tok.apply_chat_template([{"role": "user", "content": sp}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        tp_txt = tok.apply_chat_template([{"role": "user", "content": tp}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        s_lp, c_ids = per_token(stu, tok, sp_txt, comp)
        t_lp, _ = per_token(tea, tok, tp_txt, comp)
        C = min(s_lp.shape[0], t_lp.shape[0])
        s_lp, t_lp, c_ids = s_lp[:C], t_lp[:C], c_ids[:C]
        Ht, Hs = entropy(t_lp), entropy(s_lp)
        KL = (t_lp.exp() * (t_lp - s_lp)).sum(-1)          # KL(teacher||student) per position
        # region split: token index where ```fol starts in the completion
        fol_char = comp.find("```fol")
        fol_tok = len(tok(comp[:fol_char], add_special_tokens=False).input_ids)
        pos = torch.arange(C, device=Ht.device)
        for reg, m in (("reason", pos < fol_tok), ("fol", pos >= fol_tok), ("all", pos >= 0)):
            if m.any():
                agg[reg]["ht"] += Ht[m].sum().item(); agg[reg]["hs"] += Hs[m].sum().item()
                agg[reg]["kl"] += KL[m].sum().item(); agg[reg]["n"] += int(m.sum())
        used += 1
        if used <= a.debug:
            print(f"ex{used} id={r.get('id')} C={C} fol_tok={fol_tok} | reason: Ht={Ht[pos<fol_tok].mean():.2f} Hs={Hs[pos<fol_tok].mean():.2f} KL={KL[pos<fol_tok].mean():.2f}")
    print(f"\n=== teacher={a.teacher} context={a.context} student={a.student} (n={used}) ===")
    print(f"{'region':8}{'H_teacher':>11}{'H_student':>11}{'KL(t||s)':>11}{'tokens':>9}")
    for reg in ("reason", "fol", "all"):
        d = agg[reg]; n = max(1, d["n"])
        print(f"{reg:8}{d['ht']/n:>11.3f}{d['hs']/n:>11.3f}{d['kl']/n:>11.3f}{d['n']:>9}")

if __name__ == "__main__":
    main()
