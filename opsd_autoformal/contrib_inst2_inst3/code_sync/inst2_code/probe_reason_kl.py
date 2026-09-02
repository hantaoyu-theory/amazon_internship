"""Reasoning-privilege routing probe.
For each problem, measure how much the TEACHER's per-token distribution CHANGES when it conditions on
a REASONING trace (tier-1) vs on GOLD FOL (tier-3), scoring the SAME completion (the gold FOL block).
  high KL(gold-teacher || reason-teacher) => reasoning materially alters the signal => inject reasoning here
  low  KL                                  => reasoning is redundant => leave as gold-priv
This is the marginal-benefit selector for the 'mix 50 reasoning + rest gold' idea. No training.
Teacher = base model, HF forward (full-vocab logits). We tie divergence to on-disk difficulty/solver_rounds."""
import json, sys, os
import torch
sys.path.insert(0, "opsd_core"); sys.path.insert(0, "core")
from proverqa_collator import _teacher_text_tier3, _teacher_text_trace, _student_text
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = os.environ.get("PROBE_MODEL", "Qwen/Qwen3-8B")
N = int(os.environ.get("PROBE_N", "120"))

# join gold rows with their 235B solver trace (label==Gold) by (ctx,q)
rows = json.load(open("data/proverqa_train.json"))
traj = {}
for l in open("results/traj_solver.jsonl"):
    r = json.loads(l)
    if r.get("label") == "Gold":
        traj[(r["ctx"], r["q"])] = r
pool = [r for r in rows if (r["ctx"], r["q"]) in traj][:N]
print(f"[probe] {len(pool)} problems with a Gold reasoning trace (of {N} requested)")

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda")
model.eval()

def teacher_logprobs_over_completion(teacher_ctx, completion):
    """Return per-token logprob distribution rows for `completion` tokens, conditioned on teacher_ctx.
    We build [teacher_ctx + completion], forward once, take logits at the completion positions."""
    # render teacher_ctx as a chat turn, completion as the assistant answer we SCORE (teacher-forced)
    msg = [{"role": "user", "content": teacher_ctx}]
    ctx_ids = tok.apply_chat_template(msg, tokenize=True, add_generation_prompt=True, enable_thinking=True)
    comp_ids = tok(completion, add_special_tokens=False)["input_ids"]
    ids = torch.tensor([ctx_ids + comp_ids], device="cuda")
    with torch.no_grad():
        logits = model(ids).logits[0]  # [T, V]
    # positions predicting the completion tokens: the logit at index (len(ctx)+i-1) predicts comp token i
    start = len(ctx_ids) - 1
    comp_logits = logits[start:start + len(comp_ids)].float()  # [Lc, V]
    return torch.log_softmax(comp_logits, dim=-1), len(comp_ids)

def per_token_kl(lp_p, lp_q):
    # KL(P||Q) per token = sum_v exp(lp_p)*(lp_p - lp_q); mean over tokens
    p = lp_p.exp()
    kl = (p * (lp_p - lp_q)).sum(-1)  # [Lc]
    return kl

results = []
for i, r in enumerate(pool):
    gold_block = "\n".join(r["gold_fol_premises"]) + f"\n⊢ {r['gold_fol_conclusion']}"
    completion = f"```fol\n{gold_block}\n```"
    trace = traj[(r["ctx"], r["q"])]["full_text"]
    t_gold   = _teacher_text_tier3(r["ctx"], r["q"], r["gold_fol_premises"], r["gold_fol_conclusion"])
    t_reason = _teacher_text_trace(r["ctx"], r["q"], trace, solver=True)
    try:
        lp_gold, L = teacher_logprobs_over_completion(t_gold, completion)
        lp_reas, _ = teacher_logprobs_over_completion(t_reason, completion)
        kl = per_token_kl(lp_gold, lp_reas)
        results.append(dict(
            i=i, difficulty=r.get("difficulty"),
            solver_rounds=traj[(r["ctx"], r["q"])].get("solver_rounds"),
            n_prem=len(r["gold_fol_premises"]), comp_len=L,
            mean_kl=round(kl.mean().item(), 4), max_kl=round(kl.max().item(), 4),
        ))
    except Exception as e:
        results.append(dict(i=i, error=str(e)[:80]))
    if (i+1) % 20 == 0: print(f"  {i+1}/{len(pool)}")

ok = [x for x in results if "mean_kl" in x]
json.dump(results, open("/opt/dlami/nvme/claude-tmp/reason_kl_probe.json", "w"), indent=1)

import statistics as st
kls = sorted(x["mean_kl"] for x in ok)
print(f"\n===== REASONING-KL PROBE ({MODEL}, n={len(ok)}) =====")
print(f"mean per-token KL(gold-teacher || reason-teacher) over the gold completion:")
print(f"  min {kls[0]:.3f}  p25 {kls[len(kls)//4]:.3f}  median {kls[len(kls)//2]:.3f}  p75 {kls[3*len(kls)//4]:.3f}  max {kls[-1]:.3f}")
print(f"  mean {st.mean(kls):.3f}")
# does divergence concentrate on HARD / multi-round problems? (the routing hypothesis)
def bucket(key, val):
    sub=[x["mean_kl"] for x in ok if x.get(key)==val]
    return (round(st.mean(sub),3), len(sub)) if sub else (None,0)
print("\nby difficulty:", {d: bucket("difficulty", d) for d in sorted(set(x.get("difficulty") for x in ok if x.get("difficulty")))})
print("by solver_rounds:", {sr: bucket("solver_rounds", sr) for sr in sorted(set(x.get("solver_rounds") for x in ok if x.get("solver_rounds")))})
# the top-K highest-divergence problems = candidate reasoning-priv set
top = sorted(ok, key=lambda x: -x["mean_kl"])[:10]
print("\nTOP-10 highest-divergence (candidate reasoning-priv):")
for x in top: print(f"  i={x['i']:3d} kl={x['mean_kl']:.3f} diff={x.get('difficulty')} rounds={x.get('solver_rounds')} nprem={x['n_prem']}")
print(f"\n(raw -> /opt/dlami/nvme/claude-tmp/reason_kl_probe.json; errors={len(results)-len(ok)})")
