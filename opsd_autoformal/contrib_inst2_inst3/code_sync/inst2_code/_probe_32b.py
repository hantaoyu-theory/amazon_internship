import os, sys
print("PROBE: starting 32B TP=2 enforce_eager load", flush=True)
from vllm import LLM, SamplingParams
llm = LLM(model="Qwen/Qwen3-32B", tensor_parallel_size=2,
          gpu_memory_utilization=0.9, max_model_len=24576,
          enforce_eager=True, seed=0)
print("PROBE: model loaded OK", flush=True)
sp = SamplingParams(n=1, temperature=0, max_tokens=64)
out = llm.generate(["Translate to FOL: All cats are animals."], sp)
print("PROBE: generation OK, got", len(out[0].outputs[0].text), "chars", flush=True)
