#!/usr/bin/env python3
"""Difficulty calibration for knights_knaves DIRECT-answer task.
For one (n_people, depth, width) setting: generate N problems, run Qwen3-1.7B base (bare, temp0, max-new 8192),
score with the dataset's own grader. Report exact-accuracy + mean-partial + truncation rate.
Usage: kk_calibrate.py --n_people 3 --depth 2 --width 2 --num 100 --gpu 0"""
import argparse, json, os, sys
ap = argparse.ArgumentParser()
ap.add_argument("--n_people", type=int, required=True)
ap.add_argument("--depth", type=int, required=True)
ap.add_argument("--width", type=int, required=True)
ap.add_argument("--num", type=int, default=100)
ap.add_argument("--seed", type=int, default=100)
ap.add_argument("--max_new", type=int, default=8192)
ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
ap.add_argument("--out", default=None)
a = ap.parse_args()

import reasoning_gym as rg
from reasoning_gym.logic.knights_knaves import KnightsKnavesConfig, KnightsKnavesDataset
cfg = KnightsKnavesConfig(n_people=a.n_people, depth_constraint=a.depth, width_constraint=a.width,
                          size=a.num, seed=a.seed)
ds = KnightsKnavesDataset(cfg)
items = [ds[i] for i in range(len(ds))]

from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.model)
# BARE student view: the puzzle already contains the task + format instruction. Minimal system prompt.
SYS = ("You are a careful logical reasoner. Think step by step, then give the final answer in the exact "
       "format requested at the end of the problem.")
prompts = []
for it in items:
    msgs = [{"role":"system","content":SYS},{"role":"user","content":it["question"]}]
    prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

llm = LLM(model=a.model, dtype="bfloat16", gpu_memory_utilization=0.9, max_model_len=a.max_new+2048,
          enforce_eager=False, tensor_parallel_size=1)
sp = SamplingParams(temperature=0.0, max_tokens=a.max_new)
outs = llm.generate(prompts, sp)

import re
def score_termagnostic(gen, gold):
    """Per-name, last-mention role match. Term-agnostic (works for angel/devil, saint/sinner, ...).
    Excludes the format-instruction echo 'X is a angel/devil' by requiring role NOT followed by '/'."""
    gpairs = re.findall(r"(\w+)\s+is\s+an?\s+([a-z]+)", gold.lower())
    if len(gpairs) < 1: return 0.0
    low = gen.lower()
    ok = 0
    for nm, role in gpairs:
        ms = re.findall(rf"{re.escape(nm)}\s+is\s+an?\s+([a-z]+)(?!\s*/)", low)
        if ms and ms[-1] == role: ok += 1
    return 1.0 if ok == len(gpairs) else 0.0

exact=0; trunc=0; rows=[]
for it, o in zip(items, outs):
    gen = o.outputs[0].text
    fin = o.outputs[0].finish_reason
    if fin == "length": trunc += 1
    sc = score_termagnostic(gen, it["answer"])
    if sc >= 0.999: exact += 1
    rows.append({"q":it["question"][:80],"gold":it["answer"],"score":sc,"trunc":fin=="length",
                 "out_tail":gen.strip()[-160:]})
partial_sum = float(exact)  # binary now
n=len(items)
res = {"setting":f"n{a.n_people}_d{a.depth}_w{a.width}","n":n,
       "exact_acc":round(100*exact/n,1),"mean_partial":round(100*partial_sum/n,1),
       "trunc_rate":round(100*trunc/n,1),"max_new":a.max_new}
print("RESULT "+json.dumps(res))
out = a.out or f"/tmp/kk_cal_n{a.n_people}_d{a.depth}_w{a.width}.json"
json.dump({"summary":res,"rows":rows}, open(out,"w"), indent=1)
print("wrote", out)
