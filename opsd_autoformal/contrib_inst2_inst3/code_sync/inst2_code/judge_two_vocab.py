import json,sys
sys.path.insert(0,"core")
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
import judge_local as J
from collections import Counter
tok=AutoTokenizer.from_pretrained("Qwen/Qwen3-32B")
llm=LLM(model="Qwen/Qwen3-32B",tensor_parallel_size=2,gpu_memory_utilization=0.9,max_model_len=12288,enforce_eager=True)
sp=SamplingParams(temperature=0.0,max_tokens=2048)
res=json.load(open("results/judge_local/faithful_local.json"))
for tag,jin in [("FF_vocab_4b","results/judge_local/judge_in_FF_vocab_4b.json"),
                ("FF_vocab_14b","results/judge_local/judge_in_FF_vocab_14b.json")]:
    items=json.load(open(jin))["items"]
    outs=llm.generate([J.prompt(it,tok) for it in items],sp)
    c=Counter(J.parse(o.outputs[0].text) for o in outs)
    res[tag]={"faithful":c["faithful"],"unfaithful":c["unfaithful"],"no_fol":c["no_fol"],"n":len(items),"faithful_pct":round(100*c["faithful"]/len(items),1)}
    json.dump(res,open("results/judge_local/faithful_local.json","w"),indent=1)
    print(f"[judge] {tag}: faithful%={res[tag]['faithful_pct']}",flush=True)
print("DONE2")
