#!/usr/bin/env python3
"""COMMITMENT probe (Section-2 overnight): is OPD-gold's lower accuracy explained by an UN-committed
free-generation FOL output (not a content deficit)?

For each cell (peak ckpt), teacher-force the student on its OWN cached rollout, measure in the FOL
region: mean per-token entropy H and mean top-1 prob. Per problem, pair with answer_correct.
Report per cell: mean H, mean top1, acc, and corr(FOL-entropy, correct) across problems.
Prediction: OPD-gold uniquely high FOL entropy / low top1 (uncommitted); corr(H,correct) negative.
Uses base_ctx (same as the canon1p7 trajectory probe) for consistency.
"""
import json, os, sys, torch, statistics as st
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mech_entropy_kl import base_ctx

BASE = "Qwen/Qwen3-1.7B"
ROOT = "/opt/dlami/nvme/s3cells"
ROLL = "/opt/dlami/nvme/s3cells_roll_s0"
CELLS = {
    "base_opd":    "base_opd/soft/seed1/checkpoints/checkpoint-400",
    "gold_opd":    "gold_opd/soft/seed1/checkpoints/checkpoint-400",
    "base_sft":    "base_sft/seed1/checkpoints/checkpoint-400",
    "gold_sft":    "gold_sft/seed1/checkpoints/checkpoint-400",
    "base_ladder": "base_ladder/seed1/checkpoints/checkpoint-400",
    "gold_ladder": "gold_ladder/seed1/checkpoints/checkpoint-400",
}
N = int(os.environ.get("N", "300"))
OUT = os.environ.get("OUT", "results/section2/overnight/gen_commit.json")

@torch.no_grad()
def fol_stats(model, tok, prompt, comp, max_c=3072):
    p = tok(prompt, return_tensors="pt").input_ids.to(model.device)
    c = tok(comp, return_tensors="pt", add_special_tokens=False).input_ids[:, :max_c].to(model.device)
    ids = torch.cat([p, c], 1)
    lp = torch.log_softmax(model(ids).logits[0].float(), -1)
    s = p.shape[1] - 1
    comp_lp = lp[s:s + c.shape[1]]
    H = -(comp_lp.exp() * comp_lp).sum(-1)
    top1 = comp_lp.max(-1).values.exp()
    folc = comp.find("```fol")
    if folc < 0: return None
    ftok = len(tok(comp[:folc], add_special_tokens=False).input_ids)
    C = comp_lp.shape[0]
    m = torch.arange(C, device=H.device) >= ftok
    if not m.any(): return None
    return H[m].mean().item(), top1[m].mean().item()

def corr(xs, ys):
    if len(xs) < 3: return 0.0
    mx, my = st.mean(xs), st.mean(ys)
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    dx = sum((a - mx) ** 2 for a in xs) ** .5; dy = sum((b - my) ** 2 for b in ys) ** .5
    return num / (dx * dy) if dx * dy else 0.0

def main():
    tok = AutoTokenizer.from_pretrained(BASE)
    T = json.load(open("data/proverqa_test.json"))
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map="cuda:0").eval()
    res = {}; pm = None
    for name, sub in CELLS.items():
        ad = os.path.join(ROOT, sub)
        if pm is None: pm = PeftModel.from_pretrained(model, ad, adapter_name=name).eval()
        else: pm.load_adapter(ad, adapter_name=name)
        pm.set_adapter(name)
        recs = [json.loads(l) for l in open(f"{ROLL}/{name}/s400.jsonl")][:N]
        Hs, T1, OK = [], [], []; mism = 0
        for i, r in enumerate(recs):
            comp = r.get("full_text", "")
            if "```fol" not in comp or i >= len(T): continue
            g = T[i]
            if str(r.get("gold_answer")) != str(g.get("gold_answer")): mism += 1   # alignment guard
            prompt = tok.apply_chat_template([{"role": "user", "content": base_ctx(g["ctx"], g["q"])}],
                                             tokenize=False, add_generation_prompt=True, enable_thinking=False)
            out = fol_stats(pm, tok, prompt, comp)
            if out is None: continue
            h, t1 = out
            Hs.append(h); T1.append(t1); OK.append(1.0 if str(r.get("answer_correct")) == "True" else 0.0)
        if not Hs:
            res[name] = dict(H=None, top1=None, acc=None, corr_H_correct=None, n=0, align_mismatch=mism)
            print(f"[{name}] no valid FOL rollouts (n=0)", flush=True); continue
        res[name] = dict(H=st.mean(Hs), top1=st.mean(T1), acc=100 * st.mean(OK),
                         corr_H_correct=corr(Hs, OK), n=len(Hs), align_mismatch=mism,
                         per_H=[round(x, 5) for x in Hs], per_top1=[round(x, 5) for x in T1])
        print(f"[{name}] FOL H={res[name]['H']:.3f} top1={res[name]['top1']:.3f} acc={res[name]['acc']:.1f} "
              f"corr(H,correct)={res[name]['corr_H_correct']:+.2f} n={res[name]['n']} mism={mism}", flush=True)
    json.dump(res, open(OUT, "w"), indent=2); print("saved", OUT)

if __name__ == "__main__":
    main()
