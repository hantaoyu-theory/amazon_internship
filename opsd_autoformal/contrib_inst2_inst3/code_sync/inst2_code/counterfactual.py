"""Counterfactual faithfulness test. Flip a gold ground-fact (verified by solver to change the answer),
splice the negated NL sentence into the ctx, re-translate with the model, check if model's verdict flips
correctly. Faithful translator tracks the flip; a verdict-shortcutter does not. Naming-invariant (compares
VERDICTS not formulas)."""
import json,sys,re,os
sys.path.insert(0,"core")
from verify import verdict_of, extract_fol
from fol_to_smt import fol_to_smt
from verify import verdict as z3verdict

def gold_verdict(prem, concl):
    try:
        th,c=fol_to_smt(prem,concl); v,_=z3verdict(th,c,5.0,tolerant=True); return str(v)
    except Exception: return None

def is_ground(f):  # single atom, no logical structure
    return all(op not in f for op in ['∀','∃','→','∨','⊕','∧','↔'])

def negate_atom(fol):
    fol=fol.strip()
    return fol[1:].strip() if fol.startswith('¬') else '¬'+fol

def negate_sentence(nl):
    # deterministic templated NL negation for ProverQA ground sentences
    s=nl.strip().rstrip('.')
    # "X does not Y" -> "X Y"  ;  else insert "not"/"does not"
    if ' does not ' in s: return s.replace(' does not ',' ',1)+'.'
    if ' do not ' in s: return s.replace(' do not ',' ',1)+'.'
    if ' is not ' in s: return s.replace(' is not ',' is ',1)+'.'
    if ' are not ' in s: return s.replace(' are not ',' are ',1)+'.'
    if ' is ' in s: return s.replace(' is ',' is not ',1)+'.'
    if ' are ' in s: return s.replace(' are ',' are not ',1)+'.'
    # default: "X VERBs" -> "X does not VERB" (crude; flag if used)
    m=re.match(r'^(\S+)\s+(.*)$', s)
    out = f"{m.group(1)} does not {m.group(2)}." if m else "NOT("+s+")."
    return re.sub(r'(does not )(\w+?)s\b', r'\1\2', out, count=1)   # de-inflect: "does not enjoys"->"does not enjoy"

def build_flips(rec, K=3):
    """Return up to K (flipped_ctx, new_gold_verdict, which_fact) — facts whose flip changes the verdict."""
    prem=rec["gold_fol_premises"]; concl=rec["gold_fol_conclusion"]; nl2fol=rec["nl2fol"]
    base_v=gold_verdict(prem,concl)
    # invert nl2fol: fol_atom -> nl sentence
    fol2nl={v.strip():k for k,v in nl2fol.items()}
    out=[]
    for i,p in enumerate(prem):
        if not is_ground(p): continue
        flipped=negate_atom(p)
        newprem=prem[:i]+[flipped]+prem[i+1:]
        nv=gold_verdict(newprem,concl)
        if nv is None or nv==base_v: continue    # only verdict-CHANGING flips
        # find the NL sentence for this atom, negate it, splice into ctx
        nl_sent=fol2nl.get(p.strip())
        if nl_sent is None: continue
        new_nl_sent=negate_sentence(nl_sent)
        if nl_sent not in rec["ctx"]: continue    # need exact splice
        flipped_ctx=rec["ctx"].replace(nl_sent, new_nl_sent, 1)
        out.append({"orig_atom":p,"flipped_atom":flipped,"base_v":base_v,"new_v":nv,
                    "orig_sent":nl_sent,"new_sent":new_nl_sent,"flipped_ctx":flipped_ctx})
        if len(out)>=K: break
    return out

if __name__=="__main__":
    data=json.load(open("data/proverqa_test.json"))
    tot=0; probs_with=0
    for r in data[:5]:
        flips=build_flips(r,K=3)
        if flips: probs_with+=1
        tot+=len(flips)
        print(f"\n### problem gold={r['gold_answer']}  -> {len(flips)} verdict-flipping facts")
        for f in flips:
            print(f"   flip: {f['orig_atom']} -> {f['flipped_atom']}  | verdict {f['base_v']}->{f['new_v']}")
            print(f"     NL: '{f['orig_sent']}' -> '{f['new_sent']}'")
    print(f"\n5 problems: {tot} flips, {probs_with}/5 had >=1")
