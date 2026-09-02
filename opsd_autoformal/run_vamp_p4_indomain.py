"""Regenerate the in-distribution Vampire pass^4 table (tab:indomain-p4) for Qwen3-1.7B students.

For each cell qwen3_1.7b_seeing_<T>_<PRIV>_<M> across ProverQA / ProofWriter / ProntoQA:
  1. read checkpoint/<cell>/soft/seed1/stats.json -> peak_step
  2. download the IN-DOMAIN peak rollout eval_rollouts/<prefix><PRIV>_<M>_<T>_s<peak>.jsonl
  3. Vampire-score -> unbiased pass^4 = mean_i C(c_i,4)/C(8,4), c_i=#Vampire-correct of 8 (grouped by 8 positionally)
Reuses vamp_pass4.one() scoring (extract_fol + verdict_e, Vampire, timeout=3). CPU-only.

Stages (flags): --stats (peak steps), --download, --score, --all. Cache: results/qwen3_indomain_p4_vampire.json
"""
import json, os, sys, subprocess, argparse
from math import comb
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
sys.path.insert(0, "/home/ubuntu/hantaoyu/opsd_autoformal/core")
from verify import extract_fol
from fol_to_tptp import verdict_e

REGION = "eu-south-1"
BUCKET = "s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry"
SCRATCH = "/opt/dlami/nvme/vamp_p4"
ROLLDIR = os.path.join(SCRATCH, "rollouts")
CACHE = "/home/ubuntu/hantaoyu/opsd_autoformal/results/qwen3_indomain_p4_vampire.json"

# dataset -> (registry, eval-file infix). PQ has no infix; PW="pw_"; Pronto="pronto_".
DATASETS = {
    "ProverQA":    ("qwen3_proverqa_newprompt",   ""),
    "ProofWriter": ("qwen3_proofwriter_indomain", "pw_"),
    "ProntoQA":    ("qwen3_prontoqa_indomain",    "pronto_"),
}
TEACHERS = ["1.7b", "4b", "8b"]
# privilege -> column label (order matters for the table)
PRIVS = ["base", "gold", "base_syntax", "base_xor", "base_fadrop", "base_fascope", "base_coref"]
METHODS = ["sft", "opd"]


def cells():
    for ds, (reg, infix) in DATASETS.items():
        for T in TEACHERS:
            for priv in PRIVS:
                for M in METHODS:
                    cell = f"qwen3_1.7b_seeing_{T}_{priv}_{M}"
                    key = f"{ds}|{T}|{priv}|{M}"
                    base = f"{BUCKET}/{reg}/checkpoint/{cell}/soft/seed1"
                    yield {"key": key, "ds": ds, "reg": reg, "infix": infix, "T": T,
                           "priv": priv, "M": M, "cell": cell,
                           "stats_uri": f"{base}/stats.json",
                           "roll_prefix": f"{base}/eval_rollouts/eval_iclr_{infix}{priv}_{M}_{T}_s"}


def _s3_cp(uri, dst):
    r = subprocess.run(["aws", "s3", "cp", uri, dst, "--region", REGION, "--quiet"],
                       capture_output=True, text=True)
    return r.returncode == 0, r.stderr


def _s3_exists(uri):
    r = subprocess.run(["aws", "s3", "ls", uri, "--region", REGION], capture_output=True, text=True)
    return r.returncode == 0 and r.stdout.strip() != ""


def load_cache():
    return json.load(open(CACHE)) if os.path.exists(CACHE) else {}


def save_cache(c):
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    json.dump(c, open(CACHE, "w"), indent=1, sort_keys=True)


def stage_stats():
    """Download all stats.json, record peak_step + existence."""
    C = load_cache()
    items = list(cells())

    def fetch(it):
        dst = os.path.join(SCRATCH, "stats", it["key"].replace("|", "_") + ".json")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        ok, err = _s3_cp(it["stats_uri"], dst)
        if not ok:
            return it["key"], {"exists": False, "reason": "no stats.json"}
        try:
            s = json.load(open(dst))
        except Exception as e:
            return it["key"], {"exists": False, "reason": f"bad stats.json: {e}"}
        return it["key"], {"exists": True, "peak_step": s.get("peak_step"),
                           "z3_acc": s.get("metrics", {}).get("z3_acc"),
                           "z3_pass4": s.get("metrics", {}).get("pass4"),
                           "cell": it["cell"]}

    with ThreadPoolExecutor(max_workers=32) as ex:
        for key, info in ex.map(fetch, items):
            C.setdefault(key, {}).update(info)
    save_cache(C)
    miss = [k for k, v in C.items() if not v.get("exists")]
    print(f"[stats] {len(items)} cells; {len(miss)} missing stats.json")
    for k in sorted(miss):
        print("  MISSING:", k, "-", C[k].get("reason"))
    return C


def stage_download():
    """Download the peak in-domain rollout for each existing cell."""
    C = load_cache()
    os.makedirs(ROLLDIR, exist_ok=True)
    todo = [it for it in cells() if C.get(it["key"], {}).get("exists")]

    def fetch(it):
        key = it["key"]; info = C[key]; peak = info.get("peak_step")
        if peak is None:
            return key, {"roll_ok": False, "roll_reason": "no peak_step"}
        uri = f"{it['roll_prefix']}{peak}.jsonl"
        dst = os.path.join(ROLLDIR, key.replace("|", "_") + ".jsonl")
        if os.path.exists(dst) and os.path.getsize(dst) > 1000:
            return key, {"roll_ok": True, "roll_path": dst, "roll_uri": uri}
        ok, err = _s3_cp(uri, dst)
        if not ok:
            # peak rollout absent: list what steps DO exist for the diagnostic
            return key, {"roll_ok": False, "roll_reason": f"peak rollout absent: {uri}"}
        return key, {"roll_ok": True, "roll_path": dst, "roll_uri": uri}

    with ThreadPoolExecutor(max_workers=24) as ex:
        for key, info in ex.map(fetch, todo):
            C[key].update(info)
    save_cache(C)
    bad = [k for k in C if C[k].get("exists") and not C[k].get("roll_ok")]
    print(f"[download] {len(todo)} cells; {len(bad)} missing peak rollout")
    for k in sorted(bad):
        print("  NO ROLLOUT:", k, "-", C[k].get("roll_reason"))
    return C


def one(row):
    g = str(row.get("gold_answer")); prem, concl = extract_fol(row.get("full_text", ""))
    if concl is None:
        return 0
    try:
        v, _ = verdict_e(prem, concl, timeout=3); return int(str(v) == g)
    except Exception:
        return 0


def score_file(path, ex):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    assert len(rows) % 8 == 0, f"{path}: {len(rows)} rows not divisible by 8"
    vc = list(ex.map(one, rows, chunksize=4))
    n = len(rows) // 8
    acc = round(100 * sum(vc) / len(rows), 1)
    p4 = round(100 * sum(comb(sum(vc[i*8:(i+1)*8]), 4) / comb(8, 4) for i in range(n)) / n, 1)
    return acc, p4, n


def stage_score(force=False):
    C = load_cache()
    todo = [it for it in cells() if C.get(it["key"], {}).get("roll_ok")]
    ex = ProcessPoolExecutor(max_workers=180)  # one shared pool (avoid 126x fork overhead)
    try:
        for i, it in enumerate(todo):
            key = it["key"]; info = C[key]
            if info.get("vamp_pass4") is not None and not force:
                print(f"[score {i+1}/{len(todo)}] {key} CACHED p4={info['vamp_pass4']}")
                continue
            acc, p4, n = score_file(info["roll_path"], ex)
            info.update({"vamp_acc": acc, "vamp_pass4": p4, "n": n})
            save_cache(C)  # incremental, resumable
            print(f"[score {i+1}/{len(todo)}] {key} vamp_acc={acc} vamp_pass4={p4} n={n}", flush=True)
    finally:
        ex.shutdown()
    return C


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.stats or a.all:
        stage_stats()
    if a.download or a.all:
        stage_download()
    if a.score or a.all:
        stage_score(force=a.force)
    print("DONE")
