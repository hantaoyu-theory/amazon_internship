#!/usr/bin/env python3
"""Section-2 mechanism DYNAMICS (on-policy): how do the student's OWN-rollout entropy and the
teacher->student KL evolve over OPD training? For each checkpoint k we set adapter k AND use
checkpoint k's OWN rollouts (the on-policy sequences OPD actually trained on), and measure per region:
  H_student(k) = mean entropy of student(k)'s next-token dist on its own rollout  (collapse = fork-suppression)
  KL(k)        = mean KL(teacher || student(k))                                   (OPD signal; shrink=converge)
Run --context gold (teacher sees gold) and base (unprivileged) separately; compare trajectories.
"""
import json, os, argparse, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mech_entropy_kl import base_ctx, gold_ctx, entropy

@torch.no_grad()
def logps(model, tok, prompt_text, comp_ids):
    p = tok(prompt_text, return_tensors="pt").input_ids.to(model.device)
    logits = model(torch.cat([p, comp_ids], dim=1)).logits[0].float()
    lp = torch.log_softmax(logits, dim=-1)
    return lp[p.shape[1] - 1: p.shape[1] - 1 + comp_ids.shape[1]]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--context", required=True, choices=["gold", "base"])
    ap.add_argument("--student_base", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--adapters_dir", required=True)
    ap.add_argument("--rollout_dir", required=True)     # per-step s{k}.jsonl (checkpoint k's own rollouts)
    ap.add_argument("--test", default="data/proverqa_test.json")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--max_c", type=int, default=2048)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    T = json.load(open(a.test))
    tok = AutoTokenizer.from_pretrained(a.student_base)
    tea = AutoModelForCausalLM.from_pretrained(a.teacher, torch_dtype=torch.bfloat16, device_map="cuda:0").eval()
    stu = AutoModelForCausalLM.from_pretrained(a.student_base, torch_dtype=torch.bfloat16, device_map="cuda:0").eval()
    steps = sorted(int(d.split("-")[1]) for d in os.listdir(a.adapters_dir) if d.startswith("checkpoint-"))
    peft = None
    for k in steps:
        p = f"{a.adapters_dir}/checkpoint-{k}"
        if peft is None: stu = PeftModel.from_pretrained(stu, p, adapter_name=f"s{k}"); peft = stu
        else: peft.load_adapter(p, adapter_name=f"s{k}")

    out = {"context": a.context, "traj": {}}
    for k in steps:
        peft.set_adapter(f"s{k}")
        recs = [json.loads(l) for l in open(f"{a.rollout_dir}/s{k}.jsonl")]
        S = max(1, len(recs) // len(T))
        agg = {r: dict(h=0., ht=0., kl=0., n=0) for r in ("reason", "fol", "all")}
        used = 0
        for i, r in enumerate(recs):
            if used >= a.n: break
            g = T[i // S]; comp = r["full_text"]
            if "```fol" not in comp: continue
            c_ids = tok(comp, return_tensors="pt", add_special_tokens=False).input_ids[:, :a.max_c].to("cuda:0")
            sp = base_ctx(g["ctx"], g["q"])
            tp = gold_ctx(g["ctx"], g["q"], g["gold_fol_premises"], g.get("gold_fol_conclusion", "") or "") if a.context == "gold" else sp
            sp_txt = tok.apply_chat_template([{"role": "user", "content": sp}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            tp_txt = tok.apply_chat_template([{"role": "user", "content": tp}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            t_lp = logps(tea, tok, tp_txt, c_ids)
            s_lp = logps(peft, tok, sp_txt, c_ids)
            C = min(t_lp.shape[0], s_lp.shape[0]); t_lp, s_lp = t_lp[:C], s_lp[:C]
            H = entropy(s_lp); Ht = entropy(t_lp); KL = (t_lp.exp() * (t_lp - s_lp)).sum(-1)
            fol_tok = len(tok(comp[:comp.find("```fol")], add_special_tokens=False).input_ids)
            pos = torch.arange(C, device="cuda:0")
            for reg, m in (("reason", pos < fol_tok), ("fol", pos >= fol_tok), ("all", pos >= 0)):
                if m.any():
                    agg[reg]["h"] += H[m].sum().item(); agg[reg]["ht"] += Ht[m].sum().item(); agg[reg]["kl"] += KL[m].sum().item(); agg[reg]["n"] += int(m.sum())
            used += 1
        out["traj"][k] = {r: {"H_student": round(agg[r]["h"] / max(1, agg[r]["n"]), 4),
                              "H_teacher": round(agg[r]["ht"] / max(1, agg[r]["n"]), 4),
                              "KL": round(agg[r]["kl"] / max(1, agg[r]["n"]), 4), "tok": agg[r]["n"]} for r in ("reason", "fol", "all")}
        d = out["traj"][k]
        print(f"  step {k}: reason Hs={d['reason']['H_student']:.3f} Ht={d['reason']['H_teacher']:.3f} KL={d['reason']['KL']:.3f} | "
              f"fol Hs={d['fol']['H_student']:.3f} Ht={d['fol']['H_teacher']:.3f} KL={d['fol']['KL']:.3f} (n={used})")
    json.dump(out, open(a.out, "w"), indent=2)
    print(f"DONE context={a.context} -> {a.out}")

if __name__ == "__main__":
    main()
