"""Isolated vLLM-only check for Gemma-4-12B: generate -> extract_fol -> z3. The smoke test's check 5
failed only on a transient OOM (check-4's train step hadn't freed GPU0). This runs generation alone
on a clean GPU to confirm the vllm-0.19/cu128/driver-570 stack actually generates + parses."""
import sys, os
sys.path.insert(0, "core")
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from verify import accept
from train_common import SYSTEM, user_msg

import os
M = os.environ.get("G4_MODEL", "google/gemma-4-E4B-it")   # plain Gemma4ForCausalLM path (not the buggy MM 12B)
tok = AutoTokenizer.from_pretrained(M)
llm = LLM(model=M, gpu_memory_utilization=0.85, max_model_len=8192, tensor_parallel_size=1,
          enforce_eager=True)   # gemma4_unified: torch.compile graph-capture fails on the per-layer-input path
p = tok.apply_chat_template(
    [{"role": "system", "content": SYSTEM},
     {"role": "user", "content": user_msg("All cats are mammals. Fluffy is a cat.", "Fluffy is a mammal.")}],
    tokenize=False, add_generation_prompt=True, enable_thinking=True)
o = llm.generate([p], SamplingParams(temperature=0.0, max_tokens=4096))
txt = o[0].outputs[0].text
a = accept(txt, "True", "All cats are mammals. Fluffy is a cat.")
print(f"GEN_OK chars={len(txt)} label={a['label']} pred={a['pred']} exec={a['executable']}", flush=True)
print("---FOL TAIL---")
print(txt[-500:])
print("GENONLY_DONE")
