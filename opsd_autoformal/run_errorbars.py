#!/usr/bin/env python3
"""Driver: for every bar in the main results figure, locate the peak-step eval rollout jsonl
(in-domain by stats.json peak_step; OOD single file selected by the `difficulty` field, NOT the
filename tag), download it, and invoke p4_boot.py to produce a per-problem pass^4 error bar.

Prints a table: cell | target | recomputed mean pass^4 | anchor | |diff| (FLAG if >1.0) | SE | CI95.
Saves per-problem arrays via p4_boot.py to results/errorbars/<cell>__<target>.json.
"""
import json, os, re, sys, subprocess

REGION = "eu-south-1"
B = "s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry"
SCRATCH = "/opt/dlami/nvme/errorbars_rollouts"
OUTDIR = "/home/ubuntu/hantaoyu/opsd_autoformal/results/errorbars"
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(SCRATCH, exist_ok=True)
os.makedirs(OUTDIR, exist_ok=True)

_DIFF2DS = {"easy": "ProverQA", "medium": "ProverQA", "hard": "ProverQA",
            "proofwriter": "ProofWriter", "prontoqa": "ProntoQA"}
def diff_to_ds(d): return _DIFF2DS.get(str(d).strip().lower(), None)

MODE = {"ProverQA": "ow", "ProofWriter": "ow", "ProntoQA": "cwa"}

# ---- job spec: (family, teacher, registry, cell, indomain_ds, {target: anchor}) ----
# priv token in cell/filename: base | gold | base_coref | base_fadrop | base_syntax(=unpars)
def C(t, priv): return f"qwen3_1.7b_seeing_{t}_{priv}_opd"
def O(priv): return f"olmo3_7b_seeing_32b_{priv}_opd"

RPQ = "qwen3_proverqa_newprompt"; RPW = "qwen3_proofwriter_indomain"; RPR = "qwen3_prontoqa_indomain"
OPQ = "olmo3_proverqa_indomain"; OPW = "olmo3_proofwriter_indomain"

JOBS = []
def add(reg, cell, indomain_ds, targets):
    JOBS.append(dict(reg=reg, cell=cell, indomain=indomain_ds, targets=targets))

# QWEN 4B
add(RPQ, C("4b","base"),       "ProverQA",    {"ProverQA":33.2, "ProofWriter":38.7})
add(RPQ, C("4b","gold"),       "ProverQA",    {"ProverQA":42.0, "ProofWriter":40.2})
add(RPQ, C("4b","base_coref"), "ProverQA",    {"ProverQA":46.2, "ProofWriter":44.1})
add(RPW, C("4b","base"),        "ProofWriter", {"ProofWriter":53.2, "ProverQA":32.9})
add(RPW, C("4b","gold"),        "ProofWriter", {"ProofWriter":58.2, "ProverQA":18.7})
add(RPW, C("4b","base_fadrop"), "ProofWriter", {"ProofWriter":70.3, "ProverQA":34.4})
add(RPR, C("4b","base"),        "ProntoQA",    {"ProntoQA":82.5, "ProverQA":25.5})
add(RPR, C("4b","gold"),        "ProntoQA",    {"ProntoQA":89.1, "ProverQA":15.7})
add(RPR, C("4b","base_syntax"), "ProntoQA",    {"ProntoQA":83.6, "ProverQA":27.0})  # base_syntax == +Unpars
# QWEN 8B
add(RPQ, C("8b","base"),       "ProverQA",    {"ProverQA":44.0, "ProofWriter":53.7})
add(RPQ, C("8b","gold"),       "ProverQA",    {"ProverQA":47.2, "ProofWriter":56.5})
add(RPQ, C("8b","base_coref"), "ProverQA",    {"ProverQA":47.3, "ProofWriter":49.7})
add(RPW, C("8b","base"),        "ProofWriter", {"ProofWriter":76.6, "ProverQA":37.1})
add(RPW, C("8b","gold"),        "ProofWriter", {"ProofWriter":73.6, "ProverQA":23.3})
add(RPW, C("8b","base_fadrop"), "ProofWriter", {"ProofWriter":79.6, "ProverQA":39.7})
add(RPR, C("8b","base"),        "ProntoQA",    {"ProntoQA":79.4, "ProverQA":25.4})
add(RPR, C("8b","gold"),        "ProntoQA",    {"ProntoQA":89.0, "ProverQA":15.8})
add(RPR, C("8b","base_syntax"), "ProntoQA",    {"ProntoQA":79.6, "ProverQA":20.7})
# OLMO 32B->7B
add(OPQ, O("base"),        "ProverQA",    {"ProverQA":43.5, "ProofWriter":67.7})
add(OPQ, O("gold"),        "ProverQA",    {"ProverQA":49.3, "ProofWriter":59.0})
add(OPQ, O("base_coref"),  "ProverQA",    {"ProverQA":53.2, "ProofWriter":75.6})
add(OPW, O("base"),        "ProofWriter", {"ProofWriter":54.4, "ProverQA":43.4})
add(OPW, O("gold"),        "ProofWriter", {"ProofWriter":81.2, "ProverQA":33.4})
add(OPW, O("base_fadrop"), "ProofWriter", {"ProofWriter":83.6, "ProverQA":49.8})


def sh(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)

def s3_cat_head(uri):
    """First json line of an s3 object without full download."""
    p = subprocess.Popen(["aws", "s3", "cp", uri, "-", "--region", REGION],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    line = p.stdout.readline().decode("utf-8", "replace")
    try: p.kill()
    except Exception: pass
    return line

def peak_step(reg, cell):
    uri = f"{B}/{reg}/checkpoint/{cell}/soft/seed1/stats.json"
    r = sh(["aws", "s3", "cp", uri, "-", "--region", REGION])
    if r.returncode != 0: return None
    try: return json.loads(r.stdout).get("peak_step")
    except Exception: return None

def list_rollouts(reg, cell):
    pfx = f"{B}/{reg}/checkpoint/{cell}/soft/seed1/eval_rollouts/"
    r = sh(["aws", "s3", "ls", pfx, "--region", REGION])
    files = [ln.split()[-1] for ln in r.stdout.splitlines() if ln.strip().endswith(".jsonl")]
    return pfx, files

STEP_RE = re.compile(r"_s(\d+)\.jsonl$")

def locate_file(reg, cell, target, indomain_ds, peak, pfx, files):
    """Return (fname, uri) for the given target, choosing by difficulty when OOD."""
    if target == indomain_ds:
        # in-domain: pick the peak-step file among step files
        step_files = {int(STEP_RE.search(f).group(1)): f for f in files if STEP_RE.search(f)}
        if peak in step_files:
            return step_files[peak], pfx + step_files[peak]
        # fallback: max step
        if step_files:
            mx = max(step_files)
            print(f"  [warn] peak {peak} missing; using max step {mx}", file=sys.stderr)
            return step_files[mx], pfx + step_files[mx]
        return None, None
    # OOD: peek difficulty of every non-step file; pick match
    cands = [f for f in files if not STEP_RE.search(f)]
    matched = []
    for f in cands:
        line = s3_cat_head(pfx + f)
        try: ds = diff_to_ds(json.loads(line).get("difficulty"))
        except Exception: ds = None
        if ds == target:
            matched.append(f)
    if len(matched) == 1:
        return matched[0], pfx + matched[0]
    if len(matched) > 1:
        print(f"  [warn] multiple OOD files match {target}: {matched}; using {matched[0]}", file=sys.stderr)
        return matched[0], pfx + matched[0]
    return None, None


# training-dataset prefix -> disambiguates identical base/gold cell names across registries
TR = {"ProverQA": "pqtrained", "ProofWriter": "pwtrained", "ProntoQA": "prtrained"}

def run():
    results = []
    for job in JOBS:
        reg, cell, indomain = job["reg"], job["cell"], job["indomain"]
        cellkey = f"{TR[indomain]}_{cell}"
        peak = peak_step(reg, cell)
        pfx, files = list_rollouts(reg, cell)
        for target, anchor in job["targets"].items():
            mode = MODE[target]
            out = os.path.join(OUTDIR, f"{cellkey}__{target}.json")
            rec = dict(reg=reg, cell=cell, cellkey=cellkey, train_ds=indomain,
                       target=target, indomain=(target == indomain),
                       mode=mode, anchor=anchor, peak=peak, out=out)
            if os.path.exists(out):
                d = json.load(open(out))
                rec.update(mean=d["mean_pass4"], se=d["se"], lo=d["ci95_lo"], hi=d["ci95_hi"],
                           n=d["n_problems"], status="cached")
                results.append(rec); print(f"[cached] {cell} {target}: mean={d['mean_pass4']}"); continue
            fname, uri = locate_file(reg, cell, target, indomain, peak, pfx, files)
            if not uri:
                rec["status"] = "TODO_no_file"; results.append(rec)
                print(f"[TODO] {cell} {target}: no rollout located (peak={peak}, files={files})"); continue
            local = os.path.join(SCRATCH, f"{cellkey}__{target}.jsonl")
            if not (os.path.exists(local) and os.path.getsize(local) > 1000):
                cp = sh(["aws", "s3", "cp", uri, local, "--region", REGION, "--quiet"])
                if cp.returncode != 0:
                    rec["status"] = "TODO_dl_fail"; results.append(rec)
                    print(f"[TODO] {cell} {target}: download failed {uri}"); continue
            env = dict(os.environ, FOL_PROVER=os.path.join(HERE, "bin/vampire"))
            p = subprocess.run([sys.executable, os.path.join(HERE, "p4_boot.py"), local,
                                "--mode", mode, "--out", out, "--cell", cell,
                                "--train-ds", indomain,
                                "--peak-step", str(peak), "--expect-target", target,
                                "--source-uri", uri],
                               capture_output=True, text=True, env=env)
            summ = None
            for ln in p.stdout.splitlines():
                if ln.startswith("SUMMARY_JSON "):
                    summ = json.loads(ln[len("SUMMARY_JSON "):])
            if summ is None:
                rec["status"] = "TODO_score_fail"; rec["stderr"] = p.stderr[-500:]
                results.append(rec)
                print(f"[TODO] {cell} {target}: scoring failed\n{p.stderr[-800:]}"); continue
            rec.update(mean=summ["mean_pass4"], se=summ["se"], lo=summ["ci_lo"], hi=summ["ci_hi"],
                       n=summ["n_problems"], fname=fname, status="ok")
            results.append(rec)
            diff = abs(summ["mean_pass4"] - anchor)
            flag = "  <<FLAG" if diff > 1.0 else ""
            print(f"[ok] {cell} {target}: mean={summ['mean_pass4']:.2f} anchor={anchor} "
                  f"|d|={diff:.2f}{flag} SE={summ['se']} CI=[{summ['ci_lo']},{summ['ci_hi']}] file={fname}",
                  flush=True)
    json.dump(results, open(os.path.join(OUTDIR, "_summary.json"), "w"), indent=1)
    # final table
    print("\n\n===== FINAL TABLE =====")
    hdr = f"{'train':6s} {'teacher/priv cell':38s} {'target':11s} {'dom':4s} {'md':3s} {'mean':>6s} {'anch':>6s} {'|d|':>5s} {'SE':>5s} {'CI95':>16s}"
    print(hdr); print("-" * len(hdr))
    for r in results:
        trab = {"ProverQA": "PQ", "ProofWriter": "PW", "ProntoQA": "PR"}[r["train_ds"]]
        if r["status"] not in ("ok", "cached"):
            print(f"{trab:6s} {r['cell']:38s} {r['target']:11s} TODO ({r['status']})"); continue
        dom = "IN" if r["indomain"] else "OOD"
        diff = abs(r["mean"] - r["anchor"]); flag = " FLAG" if diff > 1.0 else ""
        print(f"{trab:6s} {r['cell']:38s} {r['target']:11s} {dom:4s} {r['mode']:3s} "
              f"{r['mean']:6.2f} {r['anchor']:6.1f} {diff:5.2f} {r['se']:5.2f} "
              f"[{r['lo']:6.2f},{r['hi']:6.2f}]{flag}")
    todo = [r for r in results if r["status"] not in ("ok", "cached")]
    print(f"\nTODO/unlocated: {len(todo)}")
    for r in todo:
        print(f"  {r['train_ds']}-trained {r['cell']} -> {r['target']} ({r['status']})")


if __name__ == "__main__":
    run()
