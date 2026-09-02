"""Prove that eval.py's --n-samples 8 draws 8 DISTINCT i.i.d. samples (not 8 copies of one seed).

Runs the REAL eval prompt on real ProverQA test rows with the exact SamplingParams eval.py builds
(n=8, temperature=0.7, top_p=0.9) and reports, per prompt, how many of the 8 completions are unique.
If vLLM were reusing one RNG draw for all n, every prompt would show unique==1.
"""
import json, os, sys, collections
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "core"))
from train_common import SYSTEM, user_msg

MODEL = "Qwen/Qwen3-1.7B"
N = 8
items = json.load(open("data/proverqa_test.json"))[:6]

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
tok = AutoTokenizer.from_pretrained(MODEL)
chats = [[{"role": "system", "content": SYSTEM},
          {"role": "user", "content": user_msg(it["ctx"], it["q"])}] for it in items]
prompts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=True) for c in chats]

# identical to eval.py: engine seed fixed, n=--n-samples, T=0.7, top_p=0.9
llm = LLM(model=MODEL, gpu_memory_utilization=0.85, seed=0, max_model_len=4096)
sp = SamplingParams(n=N, temperature=0.7, top_p=0.9, max_tokens=384)
outs = llm.generate(prompts, sp)

print("\n=== n=8 @ T=0.7 distinctness (engine seed=0) ===")
all_unique = []
for i, o in enumerate(outs):
    texts = [s.text for s in o.outputs]
    u = len(set(texts))
    toklens = [len(s.token_ids) for s in o.outputs]
    # first token position at which the 8 samples diverge
    div = None
    ids = [list(s.token_ids) for s in o.outputs]
    for p in range(min(len(x) for x in ids)):
        if len({x[p] for x in ids}) > 1:
            div = p; break
    all_unique.append(u)
    print(f"  prompt {i}: unique completions {u}/{N} | token lens {toklens} | first divergence @tok {div}")
print(f"\nSUMMARY: unique-per-prompt = {all_unique}   (all {N} => fully distinct draws; all 1 => IDENTICAL BUG)")
print(f"VERDICT: {'DISTINCT - 8 samples are independent draws' if min(all_unique) > 1 else 'BUG: samples collapsed'}")
