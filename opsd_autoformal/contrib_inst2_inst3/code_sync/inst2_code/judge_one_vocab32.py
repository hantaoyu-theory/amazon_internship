"""Single-cell faithfulness judge for FF_vocab_32b (the just-trained vocab-32B, peak step s150).
Loads the local Qwen-32B judge once, judges the 300 items, saves incrementally to faithful_local.json."""
import json
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
from collections import Counter
import judge_local as J   # NOTE: importing runs judge_local's module-level loop first (harmless: it
                          # re-scores cached cells as 'skip' and will also pick up any judge_in_*.json).

# judge_local already instantiated the LLM at import; reuse its objects.
llm = J.llm; tok = J.tok; sp = J.sp
OUT = "results/judge_local/faithful_local.json"
res = json.load(open(OUT))
tag = "FF_vocab_32b"
if tag not in res:
    items = json.load(open(f"results/judge_local/judge_in_{tag}.json"))["items"]
    outs = llm.generate([J.prompt(it, tok) for it in items], sp)
    c = Counter(J.parse(o.outputs[0].text) for o in outs)
    n = len(items)
    res[tag] = {"faithful": c["faithful"], "unfaithful": c["unfaithful"],
                "no_fol": c["no_fol"], "n": n, "faithful_pct": round(100*c["faithful"]/n, 1)}
    json.dump(res, open(OUT, "w"), indent=1)
print(f"[judge] {tag}: faithful%={res[tag]['faithful_pct']}  ({res[tag]})", flush=True)
print("DONE_VOCAB32")
