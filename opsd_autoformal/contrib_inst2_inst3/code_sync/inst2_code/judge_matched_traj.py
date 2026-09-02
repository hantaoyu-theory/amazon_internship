"""Matched-step trajectory judge for frontier(t1) 8b vs 14b.
Judges every step (s50..s300) of both sizes with the SAME local Qwen-32B judge,
so we can tell whether frontier-8B was merely judged at a weak checkpoint (step-selection
confound) rather than a true size effect. Incremental save (churn-safe)."""
import json, glob, re, os
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
from collections import Counter
import judge_local as J

OUT = "results/judge_local/matched_traj.json"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-32B")
llm = LLM(model="Qwen/Qwen3-32B", tensor_parallel_size=2, gpu_memory_utilization=0.9,
          max_model_len=12288, enforce_eager=True)
sp = SamplingParams(temperature=0.0, max_tokens=2048)

res = {}
if os.path.exists(OUT):
    res = json.load(open(OUT))

files = sorted(glob.glob("results/judge_local/judge_in_matched_t1_*.json"),
               key=lambda x: (0 if "_8b_" in x else 1, int(re.search(r's(\d+)\.json', x).group(1))))
for jf in files:
    d = json.load(open(jf)); tag = d["tag"]; items = d["items"]
    if tag in res:
        print(f"[judge] {tag}: cached (skip)", flush=True); continue
    outs = llm.generate([J.prompt(it, tok) for it in items], sp)
    c = Counter(J.parse(o.outputs[0].text) for o in outs)
    n = len(items)
    res[tag] = {"faithful": c["faithful"], "unfaithful": c["unfaithful"],
                "no_fol": c["no_fol"], "n": n, "faithful_pct": round(100*c["faithful"]/n, 1)}
    json.dump(res, open(OUT, "w"), indent=1)   # incremental save
    print(f"[judge] {tag}: faithful%={res[tag]['faithful_pct']}  (f{c['faithful']}/u{c['unfaithful']}/nf{c['no_fol']} n={n})", flush=True)

print("DONE_MATCHED_TRAJ")
