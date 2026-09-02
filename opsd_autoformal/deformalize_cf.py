#!/usr/bin/env python3
"""
LLM DE-FORMALIZER for compound-premise counterfactuals (recovers the ~689 CFs the regex hack mangled).
For each compound-premise verdict-changing candidate:
  1. NEGATE the premise in FOL (¬(...)), re-solve -> intended verdict (label).
  2. DE-FORMALIZE the negated premise FOL -> a single ENGLISH sentence, via a served strong model (Qwen3-32B),
     given the ORIGINAL NL sentence for style. Splice this ONE sentence into the ctx (all else verbatim).
  3. ROUND-TRIP VERIFY: re-formalize the new sentence back to FOL (same served model), substitute into the
     premise set, z3-solve the FULL theory. KEEP the CF only if it solves to the intended verdict.
This preserves the solver-verified-label guarantee: NL and FOL must agree or the item is dropped.

Served model via OpenAI-compatible vLLM endpoint (--url). Emits data/proverqa_cf_deform.json (schema matches
the clean CF set) to be MERGED with the atom/conclusion CFs.
"""
import json, sys, re, argparse, requests
sys.path.insert(0, "core")
from fol_to_smt import fol_to_smt
from verify import verdict as z3verdict, extract_fol

def solve(prem, concl):
    try:
        th, c = fol_to_smt(prem, concl); v, _ = z3verdict(th, c, 5.0, tolerant=True); return str(v)
    except Exception:
        return "None"

def neg_fol(f):
    f = f.strip()
    if f.startswith("¬"):
        i = f[1:].strip(); return i[1:-1].strip() if i.startswith("(") and i.endswith(")") else i
    return f"¬({f})"

def chat(url, model, sys_p, usr_p, temp=0.0, maxtok=256):
    # Qwen3 thinking-mode OFF: /no_think + chat_template_kwargs, so the model answers directly (fast, no <think>)
    r = requests.post(f"{url}/v1/chat/completions", json={
        "model": model, "temperature": temp, "max_tokens": maxtok,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "system", "content": sys_p},
                     {"role": "user", "content": usr_p + " /no_think"}]}, timeout=120)
    out = r.json()["choices"][0]["message"]["content"]
    return re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip()   # strip any residual think block

DEFORM_SYS = ("You rewrite a first-order-logic (FOL) formula as ONE natural-language sentence, in the style of "
  "the given example sentence. Output ONLY the sentence, no explanation, no FOL.")
REFORM_SYS = ("You translate ONE natural-language sentence into a single FOL formula using the SAME predicate "
  "names as the provided vocabulary. Use ∀ ∃ ∧ ∨ ¬ → ↔ ⊕. Output ONLY the formula.")

def deform(url, model, neg_formula, orig_nl):
    u = (f"Example sentence (style + predicate meanings):\n\"{orig_nl}\"\n\n"
         f"Rewrite this FOL formula as ONE English sentence matching that style:\n{neg_formula}\n\nSentence:")
    return chat(url, model, DEFORM_SYS, u).strip().strip('"')

def reform(url, model, sentence, vocab):
    u = (f"Vocabulary (predicate names you must use):\n{vocab}\n\nSentence:\n\"{sentence}\"\n\nFOL formula:")
    out = chat(url, model, REFORM_SYS, u).strip()
    m = re.search(r'`?([^`\n]+)`?', out)   # strip stray backticks
    return out.splitlines()[0].strip().strip('`').strip()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="data/proverqa_test.json")
    ap.add_argument("--url", default="http://localhost:8137")
    ap.add_argument("--model", default="Qwen/Qwen3-32B")
    ap.add_argument("--out", default="data/proverqa_cf_deform.json")
    ap.add_argument("--per", type=int, default=3, help="kept compound CFs per problem")
    ap.add_argument("--limit", type=int, default=100000)
    a = ap.parse_args()
    D = json.load(open(a.test))[:a.limit]
    COMP = ("⊕", "∨", "∧", "→", "↔", "∀", "∃")
    out = []; kept = dropped = 0
    for ridx, r in enumerate(D):
        prem = r["gold_fol_premises"]; concl = r["gold_fol_conclusion"]
        orig = solve(prem, concl)
        if orig not in ("True", "False", "Unknown"): continue
        n2f = r.get("nl2fol", {}) or {}; fol2nl = {v: k for k, v in n2f.items()}
        vocab = ", ".join(sorted(set(re.findall(r'[a-z_]+\(', " ".join(prem) + " " + concl))))
        per = 0
        for i, p in enumerate(prem):
            if per >= a.per: break
            if p not in fol2nl or not any(op in p for op in COMP): continue
            npf = neg_fol(p); np = list(prem); np[i] = npf
            v = solve(np, concl)
            if v not in ("True", "False", "Unknown") or v == orig: continue
            orig_nl = fol2nl[p]
            if orig_nl not in r["ctx"]: continue
            try:
                new_nl = deform(a.url, a.model, npf, orig_nl)
                if not new_nl or len(new_nl) < 5: dropped += 1; continue
                # ROUND-TRIP: re-formalize the new sentence, substitute, re-solve
                rf = reform(a.url, a.model, new_nl, vocab)
                np_check = list(prem); np_check[i] = rf
                v_check = solve(np_check, concl)
            except Exception:
                dropped += 1; continue
            if v_check != v:            # NL<->FOL disagree after round-trip -> drop
                dropped += 1; continue
            nc = dict(r)
            nc["id"] = f"{ridx}_dcf{per}"; nc["orig_id"] = r["id"]; nc["orig_rowidx"] = ridx
            nc["ctx"] = r["ctx"].replace(orig_nl, new_nl, 1)
            nc["gold_fol_premises"] = np; nc["gold_fol_conclusion"] = concl
            nc["gold_answer"] = v; nc["orig_answer"] = orig
            nc["edit_type"] = "prem_neg_compound_llm"; nc["is_concl"] = False
            nc["deform_nl"] = new_nl; nc["reform_check_fol"] = rf
            out.append(nc); kept += 1; per += 1
        if (ridx + 1) % 25 == 0:
            print(f"  [{ridx+1}/{len(D)}] kept={kept} dropped={dropped}", flush=True)
    json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)
    import collections
    print(f"DEFORM DONE: kept {kept} round-trip-verified compound CFs, dropped {dropped} -> {a.out}")
    print("gold dist:", dict(collections.Counter(x['gold_answer'] for x in out)))
    print("problems covered:", len(set(x['orig_rowidx'] for x in out)))

if __name__ == "__main__":
    main()
