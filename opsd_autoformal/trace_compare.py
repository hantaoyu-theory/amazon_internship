#!/usr/bin/env python3
"""Trace comparison (Section-2, OPD vs SFT): test the hypothesis that
  - the GOLD teacher reasons in an ANSWER-ANCHORED way ("here is the gold FOL, justify it"),
  - OPD-gold's student reasoning gets PULLED toward that (away from its own forward derivation),
  - SFT-gold's student instead IMITATES the teacher's consistent trace.
Generates a few 1.7B teacher traces (gold-ctx vs base-ctx), pairs with cached student rollouts
(OPD-gold, OPD-base, SFT-gold), prints matched reasoning side-by-side + length/leak stats.
"""
import json, ast, os, sys, re, statistics as st
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mech_entropy_kl import base_ctx, gold_ctx

BASE = "Qwen/Qwen3-1.7B"; ROLL = "/opt/dlami/nvme/s3cells_roll_s0"
N = int(os.environ.get("N", "10"))

def prem_list(g):
    p = g["gold_fol_premises"]
    if isinstance(p, str):
        try: p = ast.literal_eval(p)
        except Exception: p = [p]
    return p if isinstance(p, list) else [str(p)]

def reason(txt):
    i = txt.find("```fol"); r = txt[:i] if i >= 0 else txt
    return r.replace("<think>", "").replace("</think>", "").strip()

def functors(g):
    return set(re.findall(r'([a-z_][a-zA-Z0-9_]*)\s*\(', "\n".join(str(x) for x in prem_list(g))))

def leak(txt, funcs):  # fraction of gold predicate names quoted verbatim in the reasoning
    return (sum(1 for f in funcs if f in txt) / len(funcs)) if funcs else 0.0

T = json.load(open("data/proverqa_test.json"))[:N]
tok = AutoTokenizer.from_pretrained(BASE)
llm = LLM(model=BASE, dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=8192)
sp = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=2048)

def gen(ctxfn):
    prompts = [tok.apply_chat_template([{"role": "user", "content": ctxfn(g)}], tokenize=False, add_generation_prompt=True) for g in T]
    return [o.outputs[0].text for o in llm.generate(prompts, sp)]

tg = gen(lambda g: gold_ctx(g["ctx"], g["q"], prem_list(g), g.get("gold_fol_conclusion", "") or ""))
tb = gen(lambda g: base_ctx(g["ctx"], g["q"]))
def load(cell): return [json.loads(l) for l in open(f"{ROLL}/{cell}/s400.jsonl")][:N]
srcs = {"teacher_gold": tg, "teacher_base": tb,
        "OPDgold_student": [r["full_text"] for r in load("gold_opd")],
        "OPDbase_student": [r["full_text"] for r in load("base_opd")],
        "SFTgold_student": [r["full_text"] for r in load("gold_sft")]}

print("=== reasoning stats (n=%d) ===" % N)
print(f"{'source':>16}{'reason_chars':>13}{'gold-functor-leak':>18}")
for name, texts in srcs.items():
    rs = [reason(t) for t in texts][:N]
    lens = [len(r) for r in rs]
    leaks = [leak(rs[i], functors(T[i])) for i in range(len(rs))]
    print(f"{name:>16}{int(st.mean(lens)):>13}{st.mean(leaks):>18.2f}")

for i in (0, 1, 2):
    print(f"\n############### PROBLEM {i} (gold={T[i]['gold_answer']}) ###############")
    print("Q:", T[i]["q"][:160])
    print("GOLD FOL:", ("  ".join(str(x) for x in prem_list(T[i])))[:240])
    for name in srcs:
        print(f"\n----- {name} — reasoning (first 700 chars) -----")
        print(reason(srcs[name][i])[:700])
json.dump({name: [reason(t) for t in texts] for name, texts in srcs.items()},
          open("results/section2/overnight/trace_compare.json", "w"), indent=1)
print("\nsaved -> results/section2/overnight/trace_compare.json")
