"""INTERPRETABILITY (EXP-2): measure the per-token forward-KL(teacher||student) that soft-SFT optimizes at
INIT (fresh LoRA => student == base; fixed teacher == base). At init, student & teacher share weights and
differ ONLY by the PRIVILEGE injected into the teacher's prompt — so this KL IS the pure "signal the
privilege adds", and it drives the initial gradient magnitude.

Replicates the trainer EXACTLY (opsd_trainer.compute_loss, off_policy_static, beta=0):
  student prompt = _student_text(ctx,q) ; teacher prompt = privilege builder ; both + the fixed full_text trace.
  KL per completion token = F.kl_div(student_logp, teacher_logp, log_target=True) at temperature 1.1.
Hypothesis: KL(vocab) < KL(skeleton) < KL(gold); and KL(gold) SHRINKS as the model scales (student already
~gold-informed) -> explains vocab≈base (tiny gradient) and skeleton overtaking gold at 32B.

Usage: python measure_kl_init.py --model Qwen/Qwen3-8B --size 8b --n 100
"""
import argparse, json, os, sys
os.environ.setdefault("HF_HOME", "/opt/dlami/nvme/hf")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "opsd_core"))
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from proverqa_collator import _student_text, _teacher_text_tier3, _teacher_text_skeleton, _teacher_text_vocab

TEMP = 1.1
BUILDERS = {"gold": _teacher_text_tier3, "skeleton": _teacher_text_skeleton, "vocab": _teacher_text_vocab}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--size", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--traj", default=None, help="trace file for the fixed completion (default results/traj_priv_<size>.jsonl)")
    ap.add_argument("--max-prompt", type=int, default=1280)
    ap.add_argument("--max-comp", type=int, default=3072)
    args = ap.parse_args()
    traj = args.traj or f"results/traj_priv_{args.size}.jsonl"
    rows = [json.loads(l) for l in open(traj) if l.strip()][:args.n]
    rows = [r for r in rows if r.get("full_text") and r.get("gold_fol_premises")]
    print(f"[kl] {args.model} size={args.size} | {len(rows)} problems | traj={traj}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    @torch.no_grad()
    def logits_for(prompt_text, comp_text):
        # prompt (chat-templated, gen prompt) + fixed completion; return (completion_logits, n_comp_tokens)
        p = tok.apply_chat_template([{"role":"user","content":prompt_text}], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=True)
        p_ids = tok(p, truncation=True, max_length=args.max_prompt)["input_ids"]
        c_ids = tok(comp_text, truncation=True, max_length=args.max_comp, add_special_tokens=False)["input_ids"]
        ids = torch.tensor([p_ids + c_ids], device="cuda")
        out = model(input_ids=ids).logits[0]                 # [T, V]
        # logits predicting the completion tokens: positions (len(p)-1 .. end-1)
        comp_logits = out[len(p_ids)-1 : len(p_ids)-1+len(c_ids), :]   # [n_comp, V]
        return comp_logits, len(c_ids)

    # accumulate mean per-token KL per privilege (teacher||student), matched completion tokens
    agg = {k: [] for k in BUILDERS}
    for i, r in enumerate(rows):
        s_text = _student_text(r["ctx"], r["q"])
        s_logits, ns = logits_for(s_text, r["full_text"])        # STUDENT (NL-only prompt)
        s_logp = F.log_softmax(s_logits.float() / TEMP, dim=-1)
        for name, fn in BUILDERS.items():
            t_text = fn(r["ctx"], r["q"], r["gold_fol_premises"], r["gold_fol_conclusion"])
            t_logits, nt = logits_for(t_text, r["full_text"])    # TEACHER (privilege prompt), same completion
            n = min(ns, nt)
            t_logp = F.log_softmax(t_logits[:n].float() / TEMP, dim=-1)
            # KL(teacher || student) per token = sum_v p_t (logp_t - logp_s), matched via kl_div(log_target)
            kl = F.kl_div(s_logp[:n], t_logp, reduction="none", log_target=True).sum(-1)  # [n]
            agg[name].append(kl.mean().item())
        if (i+1) % 20 == 0: print(f"  {i+1}/{len(rows)}", flush=True)

    import statistics
    res = {"model": args.model, "size": args.size, "n": len(rows), "temp": TEMP}
    print(f"\n=== mean per-token KL(teacher||student) at INIT, {args.model} ===")
    for name in ["vocab", "skeleton", "gold"]:
        vals = agg[name]
        m = round(statistics.mean(vals), 4); sd = round(statistics.pstdev(vals), 4)
        res[name] = {"mean": m, "sd": sd}
        print(f"  {name:9s}: KL={m:.4f} (sd {sd:.4f})")
    os.makedirs("results", exist_ok=True)
    json.dump(res, open(f"results/kl_init_{args.size}.json", "w"), indent=2)
    print(f"wrote results/kl_init_{args.size}.json")

if __name__ == "__main__":
    main()
