"""Ministral-3 capability + truncation smoke. Mirrors gen.py's BASE prompt path EXACTLY
(system SYSTEM + user_base, BARE_STMT=1) and reports per-problem finish_reason / output-token
count / accept() verdict, plus aggregate capability & 8192-truncation rate.

  python smoke_ministral.py <model> <n>
"""
import os, sys, json
os.environ["BARE_STMT"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "core"))
from gen import SYSTEM, user_base
from verify import accept
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

MODEL = sys.argv[1] if len(sys.argv) > 1 else "mistralai/Ministral-3-3B-Reasoning-2512"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 10
MAXNEW = 8192

items = json.load(open(os.path.join(HERE, "data/proverqa_test.json")))[:N]
tok = AutoTokenizer.from_pretrained(MODEL)
chats = [[{"role": "system", "content": SYSTEM},
          {"role": "user", "content": user_base(it["ctx"], it["q"])}] for it in items]


def get_ids(c):
    """CORRECT Mistral tokenization: apply_chat_template(tokenize=True) renders [SYSTEM_PROMPT]/[INST]
    as SPECIAL-TOKEN IDs. The tokenize=False->string->vLLM path encodes them as literal TEXT (broken)."""
    r = tok.apply_chat_template(c, tokenize=True, add_generation_prompt=True)
    if not isinstance(r, list):          # BatchEncoding / dict -> string-key access works on both
        r = r["input_ids"]
    if r and isinstance(r[0], list):     # batched -> take the single row
        r = r[0]
    return list(r)


prompt_ids = [get_ids(c) for c in chats]
print("=== PROMPT_IDS[0] head (BOS=1, then control token) ===")
print(prompt_ids[0][:8])
plens = [len(ids) for ids in prompt_ids]
need = max(plens) + MAXNEW + 64
print(f"[budget] longest prompt {max(plens)} tok | max_new {MAXNEW} | max_model_len {need}")

from vllm import TokensPrompt
llm = LLM(model=MODEL, gpu_memory_utilization=0.85, max_model_len=need, seed=0)
sp = SamplingParams(n=1, temperature=0.7, top_p=0.9, max_tokens=MAXNEW)
outs = llm.generate([TokensPrompt(prompt_token_ids=ids) for ids in prompt_ids], sp)

ncorrect = ntrunc = nparse = 0
for it, o in zip(items, outs):
    s = o.outputs[0]
    a = accept(s.text, it["gold_answer"], it["ctx"])
    fr = s.finish_reason
    ntok = len(s.token_ids)
    ncorrect += int(bool(a["answer_correct"]))
    ntrunc += int(fr == "length")
    nparse += int(a["pred"] is not None)
    print(f"  gold={str(it['gold_answer']):>7} pred={str(a['pred']):>7} correct={a['answer_correct']} "
          f"finish={fr:>6} outtok={ntok:>5} label={a['label']}")
print(f"\n=== SMOKE {MODEL} n={N}: correct {ncorrect}/{N} | truncated(length) {ntrunc}/{N} | "
      f"pred-parsed {nparse}/{N} ===")
print("\n=== SAMPLE full_text[0] (first 2500 chars) ===\n" + outs[0].outputs[0].text[:2500])
print("\n=== SAMPLE full_text[0] (LAST 600 chars: did it reach ```fol```?) ===\n" + outs[0].outputs[0].text[-600:])
