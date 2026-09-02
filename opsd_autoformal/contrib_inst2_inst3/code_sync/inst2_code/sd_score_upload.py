"""Score a self-distill cell's checkpoint evals (canonical fixed-z3) and upload to the registry.
Usage: python sd_score_upload.py <tag> <sz> <priv>
  tag  = sd_gold_8b / sd_skel_8b / sd_vocab_8b / ... (matches results/eval_<tag>_s*.jsonl)
Uploads to registry checkpoint/qwen3_<sz>_proverqa_softsft_<priv>/:
  eval_scores.md (all ckpts, fixed-z3) + best_ckpt_traces_step<N>.jsonl (peak ckpt test rollouts).
Only scores when ALL ckpts have a complete (>=300-row) eval jsonl; else prints INCOMPLETE and exits 2.
Idempotent, no garbage."""
import json, glob, os, sys, re, subprocess
sys.path.insert(0, "core")
from verify import extract_fol, verdict as z3v
from fol_to_smt import fol_to_smt

tag, sz, priv = sys.argv[1], sys.argv[2], sys.argv[3]
REG = "s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_proverqa/checkpoint"
dst = f"{REG}/qwen3_{sz}_proverqa_softsft_{priv}"
ckdir = f"checkpoints/{tag}"

nck = len([d for d in glob.glob(f"{ckdir}/checkpoint-*") if os.path.isdir(d)])
evfiles = sorted(glob.glob(f"results/eval_{tag}_s*.jsonl"))
complete = [f for f in evfiles if sum(1 for _ in open(f)) >= 300]
if nck == 0 or len(complete) < nck:
    print(f"INCOMPLETE tag={tag} ckpts={nck} complete_evals={len(complete)}")
    sys.exit(2)

def canon(p):
    rows = [json.loads(l) for l in open(p) if l.strip()]
    if not rows: return None
    ok = 0
    for r in rows:
        try:
            a, b = extract_fol(r.get("full_text", "")); th, c = fol_to_smt(a, b); v, _ = z3v(th, c, 5.0, tolerant=True)
        except Exception:
            v = None
        if v is not None and v == r.get("gold_answer"): ok += 1
    return round(100*ok/len(rows), 1), len(rows)

rows = []
for f in complete:
    m = re.search(r"_s(\d+)\.jsonl$", f)
    if not m: continue
    r = canon(f)
    if r: rows.append((int(m.group(1)), r[0], r[1], f))
rows.sort()
if not rows:
    print("NOROWS"); sys.exit(3)
best = max(rows, key=lambda x: x[1])
md = f"# {tag} — canonical fixed-z3 raw accuracy per checkpoint (ProverQA test n=300)\n\n| step | acc% | n |\n|---|---|---|\n"
for st, a, n, _ in rows: md += f"| {st} | {a} | {n} |\n"
md += f"\n**BEST: step {best[0]} = {best[1]}%**\n"
mdpath = f"/home/ubuntu/.sd_scores_{tag}.md"
open(mdpath, "w").write(md)
subprocess.run(["aws","s3","cp",mdpath,f"{dst}/eval_scores.md","--region","eu-south-1"], capture_output=True)
subprocess.run(["aws","s3","cp",best[3],f"{dst}/best_ckpt_traces_step{best[0]}.jsonl","--region","eu-south-1"], capture_output=True)
print(f"UPLOADED tag={tag} best_step={best[0]} best_acc={best[1]} nrows={len(rows)}")
