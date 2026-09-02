#!/usr/bin/env python3
"""CONTEXT-GAP probe (Section-2 overnight): is OPD's uncommitment CONTEXTUAL (exposure) not capability?

Teacher-force each student on the gold FOL with the BARE prompt and measure the student's ENTROPY on
privilege-dependent tokens = "commitment GIVEN the correct prefix". Contrast with free-gen FOL entropy
(gen_commit, student on its OWN rollout). If teacher-forced entropy is low (committed given the right
prefix) but free-gen entropy is high, the deployment gap is exposure/context, not capability.
Prediction: the (free-gen - teacher-forced) entropy gap is LARGEST for OPD.
"""
import json, os, sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mech_entropy_kl import base_ctx, gold_ctx
from nll_absorb import BASE, ROOT, CELLS, prem_list, gold_block

N = int(os.environ.get("N", "200")); THRESH = float(os.environ.get("THRESH", "0.5"))
OUT = os.environ.get("OUT", "results/section2/overnight/context_gap.json")

@torch.no_grad()
def lp_H(model, tok, prompt, completion, max_c=1024):
    p = tok(prompt, return_tensors="pt").input_ids.to(model.device)
    c = tok(completion, return_tensors="pt", add_special_tokens=False).input_ids[:, :max_c].to(model.device)
    ids = torch.cat([p, c], 1)
    lp = torch.log_softmax(model(ids).logits[0].float(), -1)
    s = p.shape[1] - 1; comp = lp[s:s + c.shape[1]]
    tl = comp.gather(-1, c[0, :comp.shape[0]].unsqueeze(-1)).squeeze(-1)
    H = -(comp.exp() * comp).sum(-1)
    return tl, H

def main():
    T = json.load(open("data/proverqa_test.json"))[:N]
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map="cuda:0").eval()
    probs = []
    for g in T:
        comp = gold_block(g)
        bp = tok.apply_chat_template([{"role": "user", "content": base_ctx(g["ctx"], g["q"])}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        gp = tok.apply_chat_template([{"role": "user", "content": gold_ctx(g["ctx"], g["q"], prem_list(g), (g.get("gold_fol_conclusion") or ""))}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        probs.append((comp, bp, gp))
    masks = []
    for comp, bp, gp in probs:
        gl, _ = lp_H(model, tok, gp, comp); bl, _ = lp_H(model, tok, bp, comp)
        C = min(len(gl), len(bl)); masks.append(((gl[:C] - bl[:C]) > THRESH).cpu())
    def tf_ent(get):
        pd = st = al = 0.0; npd = nst = nal = 0
        for (comp, bp, gp), m in zip(probs, masks):
            _, H = get(bp, comp); C = min(len(H), len(m)); H = H[:C]; mm = m[:C].to(H.device)
            pd += H[mm].sum().item(); npd += int(mm.sum())
            st += H[~mm].sum().item(); nst += int((~mm).sum())
            al += H.sum().item(); nal += len(H)
        return dict(privdep=pd / max(1, npd), struct=st / max(1, nst), allfol=al / max(1, nal))
    res = {}
    res["base_model"] = tf_ent(lambda bp, comp: lp_H(model, tok, bp, comp))
    pm = None
    for name, sub in CELLS.items():
        ad = os.path.join(ROOT, sub)
        if pm is None: pm = PeftModel.from_pretrained(model, ad, adapter_name=name).eval()
        else: pm.load_adapter(ad, adapter_name=name)
        pm.set_adapter(name)
        res[name] = tf_ent(lambda bp, comp: lp_H(pm, tok, bp, comp))
        print(f"[{name}] teacher-forced FOL entropy: allfol={res[name]['allfol']:.3f} "
              f"privdep={res[name]['privdep']:.3f} struct={res[name]['struct']:.3f}", flush=True)
    json.dump(res, open(OUT, "w"), indent=2); print("saved", OUT)

if __name__ == "__main__":
    main()
