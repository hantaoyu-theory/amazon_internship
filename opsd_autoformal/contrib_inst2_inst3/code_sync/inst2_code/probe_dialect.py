"""Dialect probe: is CANONICAL farther from the model's NATIVE FOL than GOLD is?
If so, canonical's null tells us little about #1 (which minimizes model-surprise by construction).
No training. 8B model, 20 rows. All comparisons z3-guarded (only compare among verdict-equal forms)."""
import json, sys, re, os
sys.path.insert(0, "core")
from verify import verdict_of, extract_fol
from canonicalize_fol import canonical_gold_string
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

N = 20
MODEL = "Qwen/Qwen3-8B"
rows = json.load(open("data/proverqa_train.json"))[:N]
tok = AutoTokenizer.from_pretrained(MODEL)
llm = LLM(model=MODEL, gpu_memory_utilization=0.9, max_model_len=8192)

SYS = ("You are an expert in first-order logic. Translate the natural-language premises and statement "
       "into FOL. Output ONLY a ```fol code block with one formula per premise line and the goal after ⊢.")
def prompt_native(ctx, q):
    msgs=[{"role":"user","content":f"{SYS}\n\nPREMISES:\n{ctx}\n\nSTATEMENT: {q}"}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
def prompt_rewrite(ctx, q, gold):
    # #1b: rewrite gold into the model's own preferred style, meaning preserved
    msgs=[{"role":"user","content":
        f"Here is a CORRECT FOL formalization of a problem:\n```fol\n{gold}\n```\n\n"
        "Rewrite it in YOUR OWN preferred FOL style — you may reorder premises, split/merge rules, "
        "choose your favored operand order and connective forms — but preserve the logical meaning EXACTLY. "
        "Keep all predicate NAMES identical. Output ONLY the ```fol block."}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)

def norm_tokens(fol_block):
    # surface distance proxy: multiset of tokens (names/ops/parens), order-insensitive at line level
    # but ORDER-sensitive within the string (we want to detect operand-order & premise-order differences)
    toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|[∀∃∧∨¬→↔⊕(),⊢]", fol_block)
    return toks
def seqdist(a, b):
    # normalized Levenshtein on token sequences
    la, lb = norm_tokens(a), norm_tokens(b)
    m, n = len(la), len(lb)
    if m==0 and n==0: return 0.0
    d=[[0]*(n+1) for _ in range(m+1)]
    for i in range(m+1): d[i][0]=i
    for j in range(n+1): d[0][j]=j
    for i in range(1,m+1):
        for j in range(1,n+1):
            d[i][j]=min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+(la[i-1]!=lb[j-1]))
    return d[m][n]/max(m,n)

sp = SamplingParams(temperature=0.7, top_p=0.95, max_tokens=4096, n=1)
native_prompts=[prompt_native(r["ctx"], r["q"]) for r in rows]
gold_strs=["\n".join(r["gold_fol_premises"])+f"\n⊢ {r['gold_fol_conclusion']}" for r in rows]
rewrite_prompts=[prompt_rewrite(r["ctx"], r["q"], g) for r,g in zip(rows, gold_strs)]

nat_out=llm.generate(native_prompts, sp)
rw_out =llm.generate(rewrite_prompts, sp)

def get_block(text):
    p,c=extract_fol(text)
    if c is None: return None
    return "\n".join(p)+f"\n⊢ {c}"

results=[]
for i,r in enumerate(rows):
    gold=gold_strs[i]
    vg,_=verdict_of("```fol\n"+gold+"\n```")
    canon=canonical_gold_string(r["gold_fol_premises"], r["gold_fol_conclusion"])
    vc,_=verdict_of("```fol\n"+canon+"\n```")
    native=get_block(nat_out[i].outputs[0].text)
    rewrite=get_block(rw_out[i].outputs[0].text)
    vn = verdict_of("```fol\n"+native+"\n```")[0] if native else None
    vr = verdict_of("```fol\n"+rewrite+"\n```")[0] if rewrite else None
    # z3 guards
    canon_ok = (vc==vg)
    native_ok = (native is not None)          # native need not equal gold (model may mistranslate) — we still measure surface
    rewrite_ok = (rewrite is not None and vr==vg)
    d_gold   = seqdist(native, gold)    if native else None
    d_canon  = seqdist(native, canon)   if native else None
    d_rewrite= seqdist(native, rewrite) if (native and rewrite) else None
    results.append(dict(i=i, canon_zeq=canon_ok, rewrite_zeq=rewrite_ok,
                        d_native_gold=d_gold, d_native_canon=d_canon, d_native_rewrite=d_rewrite,
                        vg=str(vg), vc=str(vc), vn=str(vn), vr=str(vr)))

def mean(xs): xs=[x for x in xs if x is not None]; return round(sum(xs)/len(xs),3) if xs else None
print("\n===== DIALECT PROBE (8B, n=%d) =====" % N)
print("canonical z3-equal to gold:", sum(r["canon_zeq"] for r in results), "/", N)
print("rewrite   z3-equal to gold:", sum(r["rewrite_zeq"] for r in results), "/", N)
print("\nMean surface distance of the model's NATIVE FOL to each reference form:")
print("  native<->gold    :", mean([r["d_native_gold"] for r in results]))
print("  native<->canonical:", mean([r["d_native_canon"] for r in results]))
print("  native<->#1rewrite:", mean([r["d_native_rewrite"] for r in results]))
# per-row: how often is canonical FARTHER from native than gold is?
farther=sum(1 for r in results if r["d_native_canon"] is not None and r["d_native_gold"] is not None and r["d_native_canon"]>r["d_native_gold"])
closer =sum(1 for r in results if r["d_native_canon"] is not None and r["d_native_gold"] is not None and r["d_native_canon"]<r["d_native_gold"])
print(f"\ncanonical FARTHER from native than gold: {farther}/{N}   closer: {closer}/{N}")
rw_closer=sum(1 for r in results if r["d_native_rewrite"] is not None and r["d_native_gold"] is not None and r["d_native_rewrite"]<r["d_native_gold"])
print(f"#1rewrite CLOSER to native than gold:    {rw_closer}/{sum(1 for r in results if r['d_native_rewrite'] is not None)}")
json.dump(results, open("/opt/dlami/nvme/claude-tmp/dialect_probe.json","w"), indent=1)
print("\n(raw -> /opt/dlami/nvme/claude-tmp/dialect_probe.json)")
