import json,glob,re,os,sys
sys.path.insert(0,"core")
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
import judge_local as J   # reuse prompt/parse/RUBRIC
tok=AutoTokenizer.from_pretrained("Qwen/Qwen3-32B")
llm=LLM(model="Qwen/Qwen3-32B",tensor_parallel_size=2,gpu_memory_utilization=0.9,max_model_len=12288,enforce_eager=True)
sp=SamplingParams(temperature=0.0,max_tokens=2048)
d=json.load(open("results/judge_local/judge_in_t1_8b.json")); items=d["items"]
outs=llm.generate([J.prompt(it,tok) for it in items],sp)
from collections import Counter
c=Counter(J.parse(o.outputs[0].text) for o in outs)
print(f"[judge] t1_8b: faithful%={round(100*c['faithful']/len(items),1)} (f{c['faithful']}/u{c['unfaithful']}/nf{c['no_fol']} n={len(items)})")
print("DONE1")
