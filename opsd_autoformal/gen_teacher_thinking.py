#!/usr/bin/env python3
"""Is the teacher THINKING when it has the answer? Generate from the 8B teacher with gold-context vs
base-context and measure, in the reasoning region (before ```fol), on the teacher's OWN generation:
  reasoning length (tokens)   -> shorter under gold = "skips thinking, it has the answer"
  reasoning entropy (top-k)   -> lower under gold = "rote, not deliberating"
  fraction reaching ```fol
This is the direct test of "reluctant to reason since it has the answer" — on the teacher itself.
"""
import json, argparse, math, os, sys
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mech_entropy_kl import base_ctx, gold_ctx

def tok_entropy(logprobs_per_tok, upto):
    """mean entropy over the reasoning tokens, from vLLM top-k logprobs (approx over returned support)."""
    hs = []
    for d in logprobs_per_tok[:upto]:
        lps = [lp.logprob for lp in d.values()]
        ps = [math.exp(x) for x in lps]
        Z = sum(ps) or 1.0
        hs.append(-sum((p / Z) * (math.log(p / Z + 1e-12)) for p in ps))
    return sum(hs) / len(hs) if hs else 0.0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="Qwen/Qwen3-8B")
    ap.add_argument("--test", default="data/proverqa_test.json")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--max_tokens", type=int, default=4096)
    ap.add_argument("--out", default="results/section2/teacher_thinking.json")
    a = ap.parse_args()
    T = json.load(open(a.test))[:a.n]
    tok = AutoTokenizer.from_pretrained(a.teacher)
    llm = LLM(model=a.teacher, tensor_parallel_size=1, gpu_memory_utilization=0.85, dtype="bfloat16",
              max_model_len=a.max_tokens + 26000)
    sp = SamplingParams(n=1, temperature=0.7, top_p=0.95, max_tokens=a.max_tokens, logprobs=20)

    res = {}
    for ctxname in ("gold", "base"):
        prompts = []
        for r in T:
            c = gold_ctx(r["ctx"], r["q"], r["gold_fol_premises"], r.get("gold_fol_conclusion", "") or "") if ctxname == "gold" else base_ctx(r["ctx"], r["q"])
            prompts.append(tok.apply_chat_template([{"role": "user", "content": c}], tokenize=False, add_generation_prompt=True))
        outs = llm.generate(prompts, sp)
        rlens, rents, hasfol = [], [], 0
        for o in outs:
            g = o.outputs[0]; text = g.text
            fol_char = text.find("```fol")
            has = fol_char >= 0; hasfol += int(has)
            reason_txt = text[:fol_char] if has else text
            rtok = len(tok(reason_txt, add_special_tokens=False).input_ids)
            rlens.append(rtok)
            rents.append(tok_entropy(g.logprobs or [], rtok))
        res[ctxname] = {"reason_len_tok": round(sum(rlens) / len(rlens), 1),
                        "reason_entropy": round(sum(rents) / len(rents), 4),
                        "frac_reach_fol": round(hasfol / len(outs), 3), "n": len(outs)}
        print(f"[{ctxname}] reason_len={res[ctxname]['reason_len_tok']} tok  reason_entropy={res[ctxname]['reason_entropy']}  reach_fol={res[ctxname]['frac_reach_fol']}")
    json.dump(res, open(a.out, "w"), indent=2)
    g, b = res["gold"], res["base"]
    print(f"\n=== IS THE TEACHER THINKING? (gold vs base context, 8B own generation) ===")
    print(f"reasoning length : gold {g['reason_len_tok']} vs base {b['reason_len_tok']} tok  (shorter gold => skips thinking)")
    print(f"reasoning entropy: gold {g['reason_entropy']} vs base {b['reason_entropy']}      (lower gold => rote, not deliberating)")

if __name__ == "__main__":
    main()
