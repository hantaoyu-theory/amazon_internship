"""Build the per-cell stats.json for the ICLR run, and print the final ROWS-mode table.

Per cell (--tag/--cell): reads the eval summaries eval.py wrote (one JSON per checkpoint plus the
three peak-checkpoint transfer evals) and emits ONE stats.json holding every number the paper needs:

  metrics.z3_acc        mean z3 accuracy over 8 samples at the PEAK checkpoint (the headline)
  metrics.pass4         unbiased pass^4 = C(c,4)/C(8,4) at the peak checkpoint
  metrics.pass4_first4  literal "first 4 passes all correct" at the peak checkpoint
  metrics.pw_acc / pw_committal       ProofWriter-300 transfer
  metrics.folio_acc / folio_committal FOLIO-203 transfer
  z3_per_step           the full 8-checkpoint mean-accuracy series (shows WHERE the peak is)

The counterfactual set (CF-763) is NOT part of this table. Its truncation sits almost entirely in the
MANUFACTURED gold=Unknown rows -- 17.1% of CF-Unknown completions hit the 8192 cap vs 1.1% of
ProverQA's NATIVE Unknown rows, because every CF Unknown was built by negating one premise of a
provable problem, so the student chases a near-complete proof to the cap. Those rows are excluded
from the committal metric anyway, so CF cost ~1h/cell without informing anything reported.

Table mode (--table): ROWS = method, COLUMNS = teacher size (the fixed table orientation).

Usage:
  python build_iclr_stats.py --tag iclr_gold_sft_4b --dir results/iclr --cell qwen3_1.7b_seeing_4b_gold_sft \
      --priv gold --teacher 4b --method sft --peak-step 200 --out /tmp/stats.json
  python build_iclr_stats.py --table --priv gold --dir results/iclr
"""
import argparse, glob, json, os, re

RECIPE = {"steps": 400, "save_steps": 50, "n_checkpoints": 8, "effective_batch": 8,
          "lr": "5e-6", "lora_r": 64, "lora_alpha": 128, "lora_targets": "all-linear",
          "objective": "forward KL (beta=0)", "jsd_clip": "OFF (no clamp)",
          "max_completion": 8192, "max_new_gen": 8192, "max_new_eval": 8192,
          "train_rows": 1200, "gold_filter": "off (ALL 1200 rows, incorrect traces included)",
          "gen_temperature": 0.7, "rollout_temperature": 0.7,
          "eval_temperature": 0.7, "eval_samples": 8, "prompt": "BARE (BARE_STMT=1)"}


def _student(cell):
    """Student size from the cell name (qwen3_1.7b_seeing_4b_... -> 1.7b; olmo3_7b_seeing_32b_... -> 7b).

    Was hardcoded "1.7b", which silently mislabels every OLMo cell (student = Olmo-3-7B).
    """
    parts = cell.split("_")
    return parts[1] if len(parts) > 1 else "?"


def _recipe_for(pk):
    """RECIPE with the token budget taken from the run that actually happened, not the Qwen default.

    RECIPE hardcoded 8192; the OLMo grid runs at 16384 (OLMo-3-Think truncates 24% at 8192), so a
    hardcoded recipe would record a budget the cell never used. Both runners pass one $MAXTOK to gen,
    --max-completion and eval alike, so the peak checkpoint's eval summary max_new is that budget.
    """
    r = dict(RECIPE)
    mn = pk.get("max_new")
    if mn:
        r["max_completion"] = r["max_new_gen"] = r["max_new_eval"] = mn
    return r


def _load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def cell(a):
    per_step, summaries = {}, {}
    for f in glob.glob(f"{a.dir}/eval_{a.tag}_s*.json"):
        m = re.search(r'_s(\d+)\.json$', f)
        if not m:
            continue
        st = int(m.group(1)); s = json.load(open(f))
        per_step[st] = round(100 * s["answer_correct_mean"], 1)
        summaries[st] = s
    assert per_step, f"no per-checkpoint eval summaries matched {a.dir}/eval_{a.tag}_s*.json"
    peak = int(a.peak_step)
    assert peak in summaries, f"peak step {peak} has no eval summary (have {sorted(per_step)})"
    pk = summaries[peak]
    # sanity: the peak really is the argmax of the mean series
    argmax = max(per_step, key=lambda s: per_step[s])
    # tie-tolerant: the runner and this script can break exact-tie peaks differently (e.g. steps 300 & 400
    # both at the max acc). Accept any peak whose mean acc equals the max; only reject a genuinely-worse peak.
    assert per_step[peak] == per_step[argmax], f"peak-step {peak} (acc {per_step[peak]}) is below max {per_step[argmax]} @ {argmax} of {per_step}"

    # transfer slots: pw=ProofWriter, pronto=ProntoQA, pq=ProverQA (folio kept for legacy runs; FOLIO is
    # dropped from the paper). A ProverQA-native run fills pw+pronto (pq absent -> None); a
    # ProofWriter-native run fills pq+pronto. _load returns None for a missing file, so cell() never fails.
    pw, fo, pq, pr = (_load(f"{a.dir}/eval_{a.tag}_{n}.json") for n in ("pw", "folio", "pq", "pronto"))
    pct = lambda v: (round(100 * v, 1) if v is not None else None)

    st = {
        "cell": a.cell, "privilege": a.priv, "teacher": a.teacher, "student": _student(a.cell),
        "method": a.method,
        "method_desc": {"sft": "off-policy soft-KL on the teacher's privileged trace tokens",
                        "ladder": "DPS: student re-derives seeing the teacher's privileged trace; "
                                  "distill the student's re-derivation (teacher supplies targets)",
                        "opd": "on-policy: student rolls out, frozen privileged teacher scores "
                               "per-token forward KL"}[a.method],
        "objective": "soft-KL", "policy": {"sft": "off", "ladder": "off", "opd": "on"}[a.method],
        "peak_step": peak, "n_checkpoints": len(per_step),
        "z3_per_step": {str(k): per_step[k] for k in sorted(per_step)},
        "metrics": {
            "z3_acc": pct(pk["answer_correct_mean"]),
            "z3_per_sample": [round(100 * x, 1) for x in pk["per_sample_acc"]],
            "pass4": pct(pk["pass4"]), "pass4_first4": pct(pk["pass4_first4"]),
            "executable": pct(pk["executable_rate"]),
            "pw_acc": pct(pw["answer_correct_mean"]) if pw else None,
            "pw_committal": pct(pw["committal_acc"]) if pw else None,
            "folio_acc": pct(fo["answer_correct_mean"]) if fo else None,
            "folio_committal": pct(fo["committal_acc"]) if fo else None,
            "pq_acc": pct(pq["answer_correct_mean"]) if pq else None,
            "pq_committal": pct(pq["committal_acc"]) if pq else None,
            "pronto_acc": pct(pr["answer_correct_mean"]) if pr else None,
            "pronto_committal": pct(pr["committal_acc"]) if pr else None,
        },
        "recipe": _recipe_for(pk),
        "eval_protocol": ("8 samples/problem at temp 0.7; the reported accuracy is the MEAN over the 8 "
                          "(= the 8-seed average). Peak checkpoint = argmax of that mean on the in-domain "
                          "test set (ProverQA-300, or ProofWriter-300 for the ProofWriter-native run). "
                          "Transfer sets and pass^4 are computed at the peak checkpoint ONLY."),
        "transfer_sets": (", ".join(s for s, v in
                          (("ProverQA-300", pq), ("ProofWriter-300", pw), ("FOLIO-203", fo)) if v) or "none"),
        "cf_note": ("CF-763 was NOT run for this table (deliberate, not a failure). Its truncation is "
                    "concentrated in the manufactured gold=Unknown rows: 17.1% of CF-Unknown completions "
                    "hit the 8192 cap vs 1.1% of ProverQA's native Unknown rows, because each CF Unknown "
                    "was built by negating one premise of a provable problem. Those rows are excluded "
                    "from the committal metric anyway."),
    }
    if a.priv == "base" and a.teacher == "1.7b":
        st["recipe"]["teacher_temperature"] = 1.0
        st["note"] = ("base privilege + self teacher: identical weights AND a byte-identical teacher "
                      "prompt make the forward-KL gradient analytically zero, so the scorer runs at "
                      "temperature 1.0 while student rollouts stay at 0.7. Without this offset the "
                      "cell trains on bf16 rounding noise only.")
    out = json.dumps(st, indent=1)
    (open(a.out, "w").write(out + "\n") if a.out else print(out))
    if a.out:
        print(f"[stats] {a.cell}: z3={st['metrics']['z3_acc']} @s{peak}  pass4={st['metrics']['pass4']}")


def _verified_metrics(f, priv, M, T, resdir):
    """Load a per-cell stats file ONLY if it agrees with the raw eval summaries still on disk.

    The stats files live in /tmp, keyed only by (priv, method, teacher) -- so a file left behind by an
    EARLIER aborted run of the same cell sits exactly where this run's file will go, and until the cell
    finishes it is indistinguishable from a real result. Observed live: a leftover
    /tmp/stats_iclr_gold_sft_4b.json from a pre-launch smoke attempt claimed z3=31.0 @s100 while the
    actual run of that cell was scoring 67.6 @s350. Printing that into the ICLR table would be silent
    corruption, so every cell is cross-checked against the eval summary it claims to summarize.

    Returns (metrics|None, note|None).
    """
    s = json.load(open(f))
    ev = os.path.join(resdir, f"eval_iclr_{priv}_{M}_{T}_s{s['peak_step']}.json")
    if not os.path.exists(ev):
        return s["metrics"], f"{M}/{T}: UNVERIFIED (no {os.path.basename(ev)} on disk to check against)"
    live = round(100 * json.load(open(ev))["answer_correct_mean"], 1)
    if live != s["metrics"]["z3_acc"]:
        return None, (f"{M}/{T}: STALE, DROPPED -- stats says z3={s['metrics']['z3_acc']} @s{s['peak_step']} "
                      f"but {os.path.basename(ev)} says {live}. Re-run this cell; do not report it.")
    return s["metrics"], None


def table(a):
    TE = ["1.7b", "4b", "8b"]; ME = ["sft", "ladder", "opd"]
    rows, keys = {}, [("z3_acc", "z3"), ("pw_acc", "ProofWriter"),
                      ("folio_acc", "FOLIO"), ("pass4", "pass^4")]
    notes = []
    for M in ME:
        for T in TE:
            f = f"/tmp/stats_iclr_{a.priv}_{M}_{T}.json"
            if not os.path.exists(f):
                rows[(M, T)] = None
                continue
            m, note = _verified_metrics(f, a.priv, M, T, a.dir)
            rows[(M, T)] = m
            if note:
                notes.append(note)
    for key, label in keys:
        print(f"\n=== {label}  (privilege={a.priv}, student=1.7B) ===")
        print(f"{'method':<10}" + "".join(f"{t:>10}" for t in TE))
        for M in ME:
            cells = []
            for T in TE:
                m = rows[(M, T)]
                cells.append(f"{m[key]:>10}" if m and m.get(key) is not None else f"{'--':>10}")
            print(f"{M:<10}" + "".join(cells))
    if notes:
        print("\n=== PROVENANCE WARNINGS (a '--' above may be a dropped stale cell, not a missing run) ===")
        for n in notes:
            print(f"  {n}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--tag"); ap.add_argument("--cell"); ap.add_argument("--priv", required=True)
    ap.add_argument("--teacher"); ap.add_argument("--method"); ap.add_argument("--peak-step")
    ap.add_argument("--dir", default="results/iclr"); ap.add_argument("--out")
    a = ap.parse_args()
    table(a) if a.table else cell(a)


if __name__ == "__main__":
    main()
