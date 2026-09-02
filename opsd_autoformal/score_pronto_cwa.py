"""Re-score ProntoQA in-domain rollouts under CWA (closed-world) with Vampire, for tab:indomain-p4.

Per rollout row: prem,concl = extract_fol(full_text); v,_ = verdict_e(prem,concl,timeout=3).
CWA map: cwa = str(v) if str(v) in ("True","False") else "False"  (Unknown/None/Inconsistent -> False).
correct = int(cwa == str(gold_answer)). Also records open-world correct = int(str(v)==gold) on the SAME
rollout for cross-check. pass^4 = unbiased mean_i C(c_i,4)/C(8,4) over positional 8-blocks (NEVER by id).

Rollout source per cell:
  - 4B/8B CD(sft) (14 cells) -> NEW 16384 rollout at reeval16k/ peak step from reeval16k_PEAKS.txt
  - 1.7B CD + ALL OPCD (28 cells) -> existing 8192 peak rollout (cached), peak from OW json.
CPU-only. Incremental/resumable. Out: results/qwen3_indomain_p4_prontoCWA_full.json
"""
import json, os, sys
from math import comb
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, "/home/ubuntu/hantaoyu/opsd_autoformal/core")
from verify import extract_fol
from fol_to_tptp import verdict_e

OW = "/home/ubuntu/hantaoyu/opsd_autoformal/results/qwen3_indomain_p4_vampire.json"
RE16 = "/opt/dlami/nvme/vamp_p4/reeval16k"
CACHE8K = "/opt/dlami/nvme/vamp_p4/rollouts"
OUT = "/home/ubuntu/hantaoyu/opsd_autoformal/results/qwen3_indomain_p4_prontoCWA_full.json"

TEACHERS = ["1.7b", "4b", "8b"]
PRIVS = ["base", "gold", "base_syntax", "base_xor", "base_fadrop", "base_fascope", "base_coref"]
METHODS = ["sft", "opd"]


def one(row):
    """Return (ow_correct, cwa_correct) for one rollout row."""
    g = str(row.get("gold_answer"))
    prem, concl = extract_fol(row.get("full_text", ""))
    if concl is None:
        v = None
    else:
        try:
            v, _ = verdict_e(prem, concl, timeout=3)
        except Exception:
            v = None
    sv = str(v)
    ow = int(sv == g)
    cwa_lbl = sv if sv in ("True", "False") else "False"
    cwa = int(cwa_lbl == g)
    return ow, cwa


def pass4_acc(vals):
    """vals: list of per-row correctness (0/1), len%8==0. Returns (pass4, acc, n_problems)."""
    S = 8
    n = len(vals) // S
    acc = round(100 * sum(vals) / len(vals), 1)
    p4 = round(100 * sum(comb(sum(vals[i*S:(i+1)*S]), 4) / comb(S, 4) for i in range(n)) / n, 1)
    return p4, acc, n


def build_plan():
    owc = json.load(open(OW))
    man = json.load(open(os.path.join(RE16, "manifest.json")))
    # (cell,T,priv,step,avg8,uri,dst)
    re16 = {(t[1], t[2]): t for t in man}  # (T,priv)->task list [cell,T,priv,step,avg8,uri,dst]
    plan = []
    for T in TEACHERS:
        for priv in PRIVS:
            for M in METHODS:
                key = f"ProntoQA|{T}|{priv}|{M}"
                is16 = (T in ("4b", "8b") and M == "sft")
                if is16:
                    task = re16[(T, priv)]
                    peak = int(task[3]); path = task[6]; budget = 16384; src = "reeval16k"
                else:
                    j = owc[key]
                    peak = j["peak_step"]; path = j["roll_path"]; budget = 8192; src = "eval_rollouts"
                plan.append({"key": key, "T": T, "priv": priv, "M": M, "is16": is16,
                             "peak_step": peak, "path": path, "budget": budget, "source": src,
                             "ow_json_p4": owc[key].get("vamp_pass4"), "ow_json_acc": owc[key].get("vamp_acc"),
                             "ow_json_peak": owc[key].get("peak_step")})
    return plan


def main():
    plan = build_plan()
    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    ex = ProcessPoolExecutor(max_workers=176)
    try:
        for i, it in enumerate(plan):
            key = it["key"]
            if key in out and out[key].get("cwa_pass4") is not None and not os.environ.get("FORCE"):
                print(f"[{i+1}/42] {key} CACHED cwa_p4={out[key]['cwa_pass4']}", flush=True)
                continue
            if not os.path.exists(it["path"]):
                print(f"[{i+1}/42] {key} MISSING FILE {it['path']}", flush=True)
                out[key] = {**it, "MISSING": True}
                json.dump(out, open(OUT, "w"), indent=1, sort_keys=True)
                continue
            rows = [json.loads(l) for l in open(it["path"]) if l.strip()]
            nrows = len(rows)
            if nrows % 8 != 0:
                print(f"[{i+1}/42] {key} BAD ROWCOUNT {nrows}", flush=True)
                out[key] = {**it, "n_rows": nrows, "BAD_ROWCOUNT": True}
                json.dump(out, open(OUT, "w"), indent=1, sort_keys=True)
                continue
            res = list(ex.map(one, rows, chunksize=4))
            ow_vals = [r[0] for r in res]
            cwa_vals = [r[1] for r in res]
            ow_p4, ow_acc, nprob = pass4_acc(ow_vals)
            cwa_p4, cwa_acc, _ = pass4_acc(cwa_vals)
            out[key] = {"cwa_pass4": cwa_p4, "cwa_acc": cwa_acc,
                        "ow_pass4_recomputed": ow_p4, "ow_acc_recomputed": ow_acc,
                        "ow_pass4_json8k": it["ow_json_p4"], "ow_acc_json8k": it["ow_json_acc"],
                        "n_rows": nrows, "n_problems": nprob,
                        "peak_step": it["peak_step"], "budget": it["budget"], "source": it["source"],
                        "path": it["path"], "T": it["T"], "priv": it["priv"], "M": it["M"]}
            json.dump(out, open(OUT, "w"), indent=1, sort_keys=True)
            chk = "" if it["is16"] else (" OWok" if ow_p4 == it["ow_json_p4"] else f" OW-MISMATCH(json={it['ow_json_p4']})")
            print(f"[{i+1}/42] {key} b={it['budget']} s{it['peak_step']} cwa_p4={cwa_p4} cwa_acc={cwa_acc} ow_p4={ow_p4}{chk}", flush=True)
    finally:
        ex.shutdown()
    print("DONE")


if __name__ == "__main__":
    main()
