# ICLR MAIN TABLE — inst3: BASE PRIVILEGE

You own ONE of the three ICLR main tables. inst1 = gold, inst2 = vocab, inst3 = base.
Your privilege is **base**. All three instances run the SAME script with a different
argument, so nothing can drift between the tables.

## 0. READ THIS FIRST — your previous ProverQA config is BROKEN, do not reuse any of it

Two bugs invalidated the earlier ProverQA runs. Both are fixed in the code you are about to pull;
the point of this note is that you must NOT reuse old traces, old checkpoints or old eval numbers.

1. **gen.py silently truncated completions.** The vLLM engine was built BEFORE the prompts existed,
   with `max_model_len = args.max_new + 4096`. Any prompt longer than 4096 tokens ate into the
   completion budget. 40% of the DPS/ladder prompts exceed 4096 (longest measured 8754), so those
   rows got far less than the requested `--max-new` and were cut mid-derivation. gen.py now measures
   every prompt first, sets `max_model_len = max_prompt + max_new + 64`, and hard-asserts that this
   fits the model window — it refuses to run rather than truncate.
2. **Mixed length budgets.** Different runners used 4096 / 6144 / 36864. Mixing budgets is what
   produced the fake "55% ceiling" artifact earlier. Everything is now 8192, everywhere.

Consequence: **all traces are regenerated from scratch** by the script below. Your 9 registry cells
have already been wiped by inst1 (folder structure preserved, empty `stats.json` in place).

## 0b. CF-763 is DROPPED from this run (protocol change — adopt it now)

The counterfactual set is no longer evaluated. Reported metrics for all 27 cells are **z3 accuracy,
ProofWriter-300, FOLIO-203, and pass^4** — nothing else.

Why (measured, not a guess): CF truncation is concentrated in its MANUFACTURED `gold=Unknown` rows.
17.1% of CF-Unknown completions hit the 8192 cap versus 1.1% of ProverQA's NATIVE Unknown rows,
because every CF Unknown was built by negating one premise of a provable problem — so the student
chases a near-complete proof until it runs out of budget. Those rows are excluded from the committal
metric anyway, so CF burned ~1 h of GPU per cell without moving any number we report.

**If your run is already in progress, adopt this now — do not finish the old way:**

1. Stop your watchdog by its exact PID (`ps -eo pid,cmd | grep watchdog_iclr`, then `kill <pid>`).
2. Pull the three changed files: `run_iclr_table.sh`, `build_iclr_stats.py`, `watchdog_iclr.sh`.
3. If a CF eval is in flight (`ps -eo pid,cmd | grep proverqa_cf_final`), kill it by exact PID, plus
   its `VLLM::EngineCore` child. Its ProofWriter/FOLIO siblings run in parallel and are usually
   already finished, so the cell then completes normally with no CF.
4. Let the current cell finish stage 5 — wait for `INGESTED` in your main log. A `KeyError:
   'cf_committal'` printed right after `INGESTED` is harmless: it is the OLD in-memory script's
   summary echo, and the ingest itself already succeeded.
5. Restart the runner so it picks up the new script. A running bash reads its script lazily, so the
   old CF-including logic stays in memory until you restart. Kill the runner tree by exact PIDs (the
   runner, the `accelerate` launcher, the 8 `opsd_train.py` workers and their descendants), confirm
   `nvidia-smi` shows 0 MiB on all 8 GPUs, then relaunch appending so log history survives:

       nohup ./run_iclr_table.sh <priv> >> logs/iclr_<priv>.log 2>&1 &

   Cells already in the registry are skipped and existing 1200-row traces are reused, so you lose
   only the cell that happened to be mid-train.
6. Restart the watchdog, then rebuild `stats.json` for every cell you already ingested so it loses
   the `cf_*` keys (the peak step is recorded in the old stats.json):

       python3 build_iclr_stats.py --tag iclr_<priv>_<method>_<teacher> --dir results/iclr \
           --cell <cell> --priv <priv> --teacher <T> --method <M> --peak-step <PEAK> \
           --out /tmp/stats_iclr_<priv>_<method>_<teacher>.json

   then copy each to that cell's `stats.json` on S3.

CF rollouts already in the registry are left in place — nothing is deleted, they are simply not
reported.

## 1. Pull the code (exact list)

    cd ~/hantaoyu/opsd_autoformal
    S3=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal
    R="--region eu-south-1"
    for f in opsd_train.py gen.py eval.py run_iclr_table.sh build_iclr_stats.py trace_stats.py \
             check_nsample_distinct.py run_cf_table.sh watchdog_iclr.sh accelerate.yaml; do
      aws s3 cp $S3/$f ./$f $R
    done
    for f in opsd_core/opsd_trainer.py opsd_core/proverqa_collator.py opsd_core/opd_scorer.py \
             core/verify.py; do
      aws s3 cp $S3/$f ./$f $R
    done
    chmod +x run_iclr_table.sh watchdog_iclr.sh

Data files (pull any you are missing; row counts must match exactly):

    proverqa_train.json 1200 | proverqa_test.json 300
    proofwriter_gold_test.json 300 | folio_test.json 203

    for f in proverqa_train proverqa_test proofwriter_gold_test folio_test; do
      [ -f data/$f.json ] || aws s3 cp $S3/data/$f.json data/$f.json $R
    done
    python3 -c "
import json
for f,n in [('proverqa_train',1200),('proverqa_test',300),
            ('proofwriter_gold_test',300),('folio_test',203)]:
    k=len(json.load(open(f'data/{f}.json'))); print(f, k, 'OK' if k==n else f'WRONG expected {n}')"

## 2. Run it

    cd ~/hantaoyu/opsd_autoformal
    nohup ./run_iclr_table.sh base > logs/iclr_base.log 2>&1 &

That is the entire job. It needs **all 8 GPUs**. Before starting, check `nvidia-smi` and stop any
leftover job by its **exact PID** (`kill <pid>`) — never a broad or compound `pkill`.

Monitor:

    tail -f logs/iclr_base.log
    cat logs/iclr_base.failures     # empty == nothing failed

The script is resumable: a cell whose adapters are already in the registry is skipped, and existing
traces with 1200 rows are reused. If it dies, just relaunch the same command.

Before launching, clear any leftover per-cell stats from an earlier aborted attempt — they live in
`/tmp` keyed only by (privilege, method, teacher), so an old file sits exactly where this run's will go
and reads as a real result until the cell overwrites it:

    rm -f /tmp/stats_iclr_base_*.json

`build_iclr_stats.py` also cross-checks every cell against its eval summary and DROPS any file that
disagrees, printing a `PROVENANCE WARNINGS` block — so a `--` in the final table can mean "stale cell
dropped", not "not run". Always read that block.

## 2b. Start the watchdog (do this right after launching the run)

    nohup ./watchdog_iclr.sh base > logs/wd_iclr_base.out 2>&1 &
    tail -f logs/wd_iclr_base.log

It polls every 2 min and self-heals. Before trusting it, run the self-test — it prints every health
signal, takes no action, and exits:

    WD_SELFTEST=1 ./watchdog_iclr.sh base

Expect `detector proof (NCCL) : 3 hits ... OK`, `detector proof (OOM) : 1 hits OK`, and on a healthy
run `NEWEST SUB-LOG age` of a few seconds with verdict HEALTHY. If a detector says BROKEN, do not
trust the watchdog — report it.

What it fixes by itself: a dead orchestrator, a hang (25 min of no sub-log output with all GPUs
idle), and an NCCL heartbeat/collective abort (the failure that killed the KK run 5.5 h in). All are
handled by killing the tree **by exact PID** and relaunching — the runner is resumable and skips
cells already in the registry. There is a 15 min relaunch cooldown and a cap of 6 relaunches.

What it escalates to a Claude agent instead of blindly retrying: CUDA OOM, a wedge (60 min silent but
GPUs busy), a non-empty `.failures`, a cell that trained 0 checkpoints, an S3-vs-local adapter count
mismatch, and 3 relaunches with no cell completing. The agent is told it may NOT change any protocol
constant (8192, 400 steps/save-50, 8 eval samples, temp 0.7, forward KL beta 0, clipping off, all
1200 rows) — if that is the only fix, it must stop and write the recommendation to the watchdog log.

Important: health is measured from the **sub-logs** (`logs/iclr_base_*_train.log`,
`logs/eval_iclr_base_*.log`), never the main log. The main log is silent by design for ~14 min
during a static-train cell, ~3.5 h during an opd cell, and ~90 min during stage 4, so a naive
"main log unchanged => hung" rule would kill a perfectly healthy run.

## 3. What it does — the 9 cells

Student is always a **base Qwen3-1.7B**. Teachers are **Qwen3-1.7B / 4B / 8B** carrying the
base privilege. 3 teachers x 3 methods:

| method   | token positions come from            | target distribution comes from     | policy |
|----------|--------------------------------------|------------------------------------|--------|
| `sft`    | the teacher's own privileged trace   | privileged teacher                 | off    |
| `ladder` | the student's re-derivation          | privileged teacher                 | off    |
| `opd`    | the student's own rollout            | privileged teacher                 | on     |

`ladder` = DPS: the teacher's privileged trace is shown in-context to the student, the student
RE-DERIVES its own reasoning at temp 0.7, and we distill on the student's re-derivation tokens.

Your 9 registry cells:

    qwen3_1.7b_seeing_1.7b_base_sft
    qwen3_1.7b_seeing_1.7b_base_ladder
    qwen3_1.7b_seeing_1.7b_base_opd
    qwen3_1.7b_seeing_4b_base_sft
    qwen3_1.7b_seeing_4b_base_ladder
    qwen3_1.7b_seeing_4b_base_opd
    qwen3_1.7b_seeing_8b_base_sft
    qwen3_1.7b_seeing_8b_base_ladder
    qwen3_1.7b_seeing_8b_base_opd

Stages, in order:
- **0** — teacher traces: each teacher generates 1200 traces with the base-privileged prompt
  (`gen.py` with NO privilege flag — the teacher sees the BARE NL, i.e. byte-identical to the
  student's prompt; training uses `--hint opd`), temp 0.7, 8192 tokens, 8-way sharded across the
  GPUs. Pushed to
  `registry/.../traces/model_quality/qwen3_<T>_baseprivilege/`.
- **1** — DPS re-derivations: the 1.7B student re-derives having seen each teacher's trace
  (`--hint ladder --author-traj <teacher trace>`). Pushed to
  `registry/.../traces/base_model_quality_after_seeing_traces/qwen3_1.7b_seeing_<T>_withbase/`.
- **2** — train each cell: 400 steps, save every 50 => 8 checkpoints.
- **3** — eval every checkpoint on ProverQA-300, temp 0.7, **8 samples per problem**; the reported
  accuracy is the MEAN over the 8. Peak checkpoint = argmax of that mean.
- **4** — peak checkpoint ONLY: ProofWriter (300), FOLIO (203), same temp/samples. pass^4 also
  comes from the peak checkpoint. **CF-763 is NOT run** — see section 0b.
- **5** — write `stats.json`, upload the 8 adapters + eval rollouts to the registry cell, then
  delete the local checkpoint directory.

## 4. The protocol — do not change any of this

    budget            8192 tokens EVERYWHERE: trace gen, training completion, teacher KL, all evals
    prompt            BARE (BARE_STMT=1). The script exports it; do not unset it.
    training rows      ALL 1200 (--no-gold-filter). Rows whose trace is INCORRECT are kept on
                       purpose: dropping them would confound the comparison with teacher capability.
    objective         forward KL, beta 0.0
    clipping          OFF (--jsd-clip off => no per-token clamp at all, not a large sentinel)
    steps             400, save every 50, save-limit 20  => 8 checkpoints per cell
    effective batch   8 (bs 1 x grad-accum 1 x 8 processes)
    lr / LoRA         5e-6 / r64 alpha128, all linear projections
    temperatures      trace gen 0.7 | on-policy rollout 0.7 | eval 0.7
    eval              8 samples per problem, mean over the 8 == the "8-seed average".
                      Training happens ONCE. It is the EVAL that is repeated 8 times.
    peak selection    highest MEAN z3 accuracy on ProverQA-300; CF / ProofWriter / FOLIO / pass^4
                      are reported at THAT checkpoint only
    pass^4            unbiased C(c_i,4)/C(8,4) over the 8 samples, plus the literal
                      "first 4 samples all correct" form. Both land in stats.json.
    out of scope      14B and 32B teachers; the 4B student. Do not run them.

The 8 eval samples are 8 genuinely independent draws, not 8 copies of one seed: vLLM `n=8` at
T=0.7 draws i.i.d. completions. Verified with `python3 check_nsample_distinct.py` —
`unique-per-prompt = [8,8,8,8,8,8]`, first divergence at token 6-13. Run it yourself if you want.

### The base x 1.7B corner needs a scorer offset — it is already handled, do not remove it

With the `base` privilege the teacher sees the BARE NL, i.e. a prompt byte-identical to the
student's. When the teacher is also 1.7B, teacher and student start from identical weights (LoRA
B=0), so at init the forward KL is analytically ZERO at every token position and the gradient
vanishes. This hits ALL THREE of your 1.7B cells (sft, ladder and opd), not just opd — which tokens
get scored is irrelevant when the two distributions are equal everywhere.

The fix, already in the script for exactly those three cells, is `--teacher-temperature 1.0`: it
divides the TEACHER logits only, so the scorer becomes a genuinely different distribution while the
student keeps rolling out / being trained at 0.7. It never touches sampling.

Measured on a real 2-step run of that cell shape: loss **0.0006** without the offset (that is the
bf16 rounding-noise floor — the cell would be training on nothing) vs **0.0125** with it, ~21x
higher, grad_norm 0.366. `stats.json` records `teacher_temperature: 1.0` and an explanatory `note`
for these three cells so the paper can state it.

## 5. Registry rules

- Do **NOT** change the registry folder structure. Cells are
  `registry/qwen3_proverqa_newprompt/checkpoint/<cell>/soft/seed1/` with
  `stats.json`, `checkpoints/checkpoint-*/`, `eval_rollouts/`.
- Ingest each cell as soon as its checkpoints exist — the script already does this; do not batch it
  up to the end.
- Only ever touch the 9 cells listed above. Do not write to another privilege's folders.
- Do not upload anything except adapters, eval rollouts, traces and stats.json. No logs, no
  optimizer state, no tokenizer copies.
- Checkpoints go to `/opt/dlami/nvme/ckpt_iclr`, never to root. The script deletes each local cell
  after it is on S3.
- Region is `eu-south-1` on every aws call.

## 6. When you are done

Post the 4 tables the script prints (z3, ProofWriter, FOLIO, pass^4) — ROWS = method,
COLUMNS = teacher size — plus the contents of `logs/iclr_base.failures`. If a cell failed, say
which and why; do not silently drop it from the table.

These numbers go straight into the ICLR submission. If anything looks wrong — a stage that skipped,
a trace with a high truncation rate, an accuracy that moves in a direction that makes no sense —
stop and report it instead of pressing on.
