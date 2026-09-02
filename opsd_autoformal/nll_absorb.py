#!/usr/bin/env python3
"""ABSORPTION probe (Section-2 overnight): did each trained student ABSORB the gold FOL content?

Teacher-force each student on [bare-prompt] + [gold FOL block] and measure per-token NLL of the gold
FOL, split into:
  - privilege-dependent tokens: positions where putting the gold FOL in-context RAISES the token's
    prob under the BASE model (gold_ctx vs base_ctx logprob diff > THRESH) == the gold-specific content
    (predicate names, the exact symbols). These are the tokens the privilege actually carries.
  - structural tokens: everything else (parens, operators, common words) -- predictable either way.

Low NLL on privilege-dependent tokens == the student learned to PRODUCE the gold content.
Hypothesis: SFT/DPS-gold << OPD-gold (SFT/DPS put gold in the trajectory; OPD only critiques a
gold-free rollout). base cells are the floor.
"""
import json, ast, os, sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mech_entropy_kl import base_ctx, gold_ctx

BASE = "Qwen/Qwen3-1.7B"
ROOT = "/opt/dlami/nvme/s3cells"
CELLS = {
    "base_opd":    "base_opd/soft/seed1/checkpoints/checkpoint-400",
    "gold_opd":    "gold_opd/soft/seed1/checkpoints/checkpoint-400",
    "base_sft":    "base_sft/seed1/checkpoints/checkpoint-400",
    "gold_sft":    "gold_sft/seed1/checkpoints/checkpoint-400",
    "base_ladder": "base_ladder/seed1/checkpoints/checkpoint-400",
    "gold_ladder": "gold_ladder/seed1/checkpoints/checkpoint-400",
}
N = int(os.environ.get("N", "200"))
THRESH = float(os.environ.get("THRESH", "0.5"))
OUT = os.environ.get("OUT", "results/section2/overnight/nll_absorb.json")

def prem_list(g):
    p = g["gold_fol_premises"]
    if isinstance(p, str):
        try: p = ast.literal_eval(p)
        except Exception: p = [p]
    return p if isinstance(p, list) else [str(p)]

def gold_block(g):
    prem = prem_list(g); concl = (g.get("gold_fol_conclusion") or "").strip()
    body = "\n".join(str(x) for x in prem) + (f"\n⊢ {concl}" if concl else "")
    return "```fol\n" + body + "\n```"

@torch.no_grad()
def tok_lp(model, tok, prompt, completion, max_c=1024):
    p = tok(prompt, return_tensors="pt").input_ids.to(model.device)
    c = tok(completion, return_tensors="pt", add_special_tokens=False).input_ids[:, :max_c].to(model.device)
    ids = torch.cat([p, c], 1)
    lp = torch.log_softmax(model(ids).logits[0].float(), -1)
    s = p.shape[1] - 1
    comp = lp[s:s + c.shape[1]]
    return comp.gather(-1, c[0, :comp.shape[0]].unsqueeze(-1)).squeeze(-1)   # [C] logprob of the gold tokens

def main():
    T = json.load(open("data/proverqa_test.json"))[:N]
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map="cuda:0").eval()

    probs = []
    for g in T:
        comp = gold_block(g)
        bp = tok.apply_chat_template([{"role": "user", "content": base_ctx(g["ctx"], g["q"])}],
                                     tokenize=False, add_generation_prompt=True, enable_thinking=False)
        gp = tok.apply_chat_template([{"role": "user", "content": gold_ctx(g["ctx"], g["q"], prem_list(g), (g.get("gold_fol_conclusion") or ""))}],
                                     tokenize=False, add_generation_prompt=True, enable_thinking=False)
        probs.append((comp, bp, gp))

    # Phase A: privilege-dependent masks from the BASE model (gold-ctx vs base-ctx), computed ONCE
    masks = []
    for comp, bp, gp in probs:
        g_lp = tok_lp(model, tok, gp, comp); b_lp = tok_lp(model, tok, bp, comp)
        C = min(len(g_lp), len(b_lp))
        masks.append(((g_lp[:C] - b_lp[:C]) > THRESH).cpu())
    frac_pd = sum(m.float().mean().item() for m in masks) / len(masks)

    def student_nll(get_lp):
        pd = st = 0.0; npd = nst = 0
        for (comp, bp, gp), m in zip(probs, masks):
            lp = get_lp(bp, comp); C = min(len(lp), len(m)); lp = lp[:C]; mm = m[:C].to(lp.device)
            nll = -lp
            pd += nll[mm].sum().item(); npd += int(mm.sum())
            st += nll[~mm].sum().item(); nst += int((~mm).sum())
        return pd / max(1, npd), st / max(1, nst)

    res = {}
    res["base_model"] = student_nll(lambda bp, comp: tok_lp(model, tok, bp, comp))   # BEFORE wrapping in PEFT

    pm = None
    for name, sub in CELLS.items():
        ad = os.path.join(ROOT, sub)
        if pm is None:
            pm = PeftModel.from_pretrained(model, ad, adapter_name=name).eval()
        else:
            pm.load_adapter(ad, adapter_name=name)
        pm.set_adapter(name)
        res[name] = student_nll(lambda bp, comp: tok_lp(pm, tok, bp, comp))
        print(f"[{name}] NLL privdep={res[name][0]:.3f} struct={res[name][1]:.3f}", flush=True)

    print(f"\npriv-dep token fraction: {frac_pd:.3f}  (n={len(T)})")
    print(f"{'cell':>12}{'NLL_privdep':>13}{'NLL_struct':>12}")
    for k, (pd, stc) in res.items():
        print(f"{k:>12}{pd:>13.3f}{stc:>12.3f}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({"frac_privdep": frac_pd, "n": len(T), "thresh": THRESH,
               "nll": {k: {"privdep": v[0], "struct": v[1]} for k, v in res.items()}},
              open(OUT, "w"), indent=2)
    print("saved ->", OUT)

if __name__ == "__main__":
    main()
