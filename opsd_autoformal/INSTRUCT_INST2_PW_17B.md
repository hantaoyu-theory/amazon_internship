# PROOFWRITER-NATIVE TABLE — inst2: 1.7B TEACHER

You own ONE of the two ProofWriter-native tables. **inst2 = 1.7B teacher, inst3 = 4B teacher.**
Both instances run the SAME script (`run_iclr_table_pw.sh`) with a different teacher argument, so
nothing can drift between the two tables. Your argument is **`1.7b`**.

Each instance trains a **base Qwen3-1.7B student** under **2 privileges (gold, base) × 3 methods
(sft, ladder=DPS, opd=OPSD) = 6 cells**. vocab and the 8B teacher are NOT part of this run.

## 0. What this run is (and why the config is exactly the ProverQA config)

This is the SAME experiment as the ICLR main table (`run_iclr_table.sh`), but **trained and evaluated
in-domain on ProofWriter** instead of ProverQA. Purpose: confirm the OPD coreference-split liability
replicates on a SECOND in-domain dataset. ProofWriter is **XOR/⊕-FREE**, so the dropped-⊕ marker is
inert here and coref-split carries the story cleanly.

Everything else is bit-for-bit identical to the fixed ICLR protocol — **8192 token budget everywhere,
temp 0.7, 8 eval samples, 400 steps / save-50, forward-KL β=0, clipping OFF, ALL 1200 training rows
(`--no-gold-filter`), BARE prompt (`BARE_STMT=1`), LoRA r64/α128 all-linear.** The two runs differ
ONLY in the training/eval corpus. Do not change any of these — see §4.

The gen-truncation and mixed-budget bugs that invalidated the *earlier* ProverQA runs are already
fixed in the code you are about to pull (gen.py measures each prompt and hard-asserts the window fits;
everything is 8192). There is **nothing to migrate**: the ProofWriter-native registry
(`qwen3_proofwriter_indomain`) is brand-new and empty, so you start from a clean slate.

## 0b. CF-763 is NOT part of this run

The counterfactual set is not evaluated. Reported metrics for all 6 cells are **z3 accuracy on
ProofWriter, the ProverQA-300 transfer, FOLIO-203, and pass^4** — nothing else. (CF truncation
concentrates in its manufactured `gold=Unknown` rows — 17.1% hit the 8192 cap vs 1.1% of native
Unknown — and those rows are excluded from the committal metric anyway, so it cost ~1 h/cell without
moving any reported number.)

## 1. Pull the code (exact list)

    cd ~/hantaoyu/opsd_autoformal
    S3=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal
    R="--region eu-south-1"
    for f in opsd_train.py gen.py eval.py run_iclr_table_pw.sh build_iclr_stats.py trace_stats.py \
             check_nsample_distinct.py watchdog_iclr_pw.sh accelerate.yaml; do
      aws s3 cp $S3/$f ./$f $R
    done
    for f in opsd_core/opsd_trainer.py opsd_core/proverqa_collator.py opsd_core/opd_scorer.py \
             core/verify.py; do
      aws s3 cp $S3/$f ./$f $R
    done
    chmod +x run_iclr_table_pw.sh watchdog_iclr_pw.sh

`opsd_train.py` is in the list on purpose — it is the file most often forgotten in a sync, and it
holds the `--tier`/`--hint` argparse choices this run depends on. Pull it even if you "have it".

Data files (pull any you are missing; row counts must match EXACTLY):

    proofwriter_gold_train.json 1200  (IN-DOMAIN training corpus — new for this run)
    proofwriter_gold_test.json  300   (IN-DOMAIN test, peak selection)
    proverqa_test.json          300   (OOD transfer flip)
    folio_test.json             203   (OOD transfer)

    for f in proofwriter_gold_train proofwriter_gold_test proverqa_test folio_test; do
      [ -f data/$f.json ] || aws s3 cp $S3/data/$f.json data/$f.json $R
    done
    python3 -c "
import json
for f,n in [('proofwriter_gold_train',1200),('proofwriter_gold_test',300),
            ('proverqa_test',300),('folio_test',203)]:
    k=len(json.load(open(f'data/{f}.json'))); print(f, k, 'OK' if k==n else f'WRONG expected {n}')"

## 2. Run it

    cd ~/hantaoyu/opsd_autoformal
    rm -f /tmp/stats_iclr_pw_*.json          # clear any stale per-cell stats from an aborted attempt
    nohup ./run_iclr_table_pw.sh 1.7b > logs/iclr_pw_1.7b.log 2>&1 &

That is the entire job. It needs **all 8 GPUs**. Before starting, check `nvidia-smi` and stop any
leftover job by its **exact PID** (`kill <pid>`) — never a broad or compound `pkill`.

Monitor:

    tail -f logs/iclr_pw_1.7b.log
    cat logs/iclr_pw_1.7b.failures     # empty == nothing failed

The script is resumable: a cell whose adapters are already in the registry is skipped, and existing
1200-row traces are reused. If it dies, relaunch the same command.

Per-cell stats live in `/tmp` keyed only by (privilege, method, teacher), so an old file sits exactly
where this run's will go and reads as a real result until the cell overwrites it — hence the `rm -f`
above. `build_iclr_stats.py` also cross-checks every cell against its eval summary and DROPS any file
that disagrees, printing a `PROVENANCE WARNINGS` block, so a `--` in a table can mean "stale cell
dropped", not "not run". Always read that block.

## 2b. Start the watchdog (right after launching the run)

    nohup ./watchdog_iclr_pw.sh 1.7b > logs/wd_iclr_pw_1.7b.out 2>&1 &
    tail -f logs/wd_iclr_pw_1.7b.log

It polls every 2 min and self-heals. Before trusting it, run the self-test — it prints every health
signal, takes no action, and exits:

    WD_SELFTEST=1 ./watchdog_iclr_pw.sh 1.7b

Expect `detector proof (NCCL) : 3 hits ... OK`, `detector proof (OOM) : 1 hits OK`, and — once the
run is live — a `NEWEST SUB-LOG age` of a few seconds with verdict HEALTHY. Before the run starts you
will see `orchestrator alive: NO` and a stale sub-log age; that is correct. If a detector says BROKEN,
do not trust the watchdog — report it.

What it fixes by itself (by killing the tree **by exact PID** and relaunching — resumable, skips
ingested cells): a dead orchestrator, a hang (25 min of no sub-log output with all GPUs idle), and an
NCCL heartbeat/collective abort (the failure that killed the KK run 5.5 h in). 15 min relaunch
cooldown, cap of 6 relaunches.

What it escalates to a Claude agent instead of blindly retrying: CUDA OOM, a wedge (60 min silent but
GPUs busy), a non-empty `.failures`, a cell that trained 0 checkpoints, an S3-vs-local adapter-count
mismatch, and 3 relaunches with no cell completing. The agent may NOT change any protocol constant.

Health is measured from the **sub-logs** (`logs/iclr_pw_*_train.log`, `logs/eval_iclr_pw_*.log`),
never the main log — the main log is silent by design for ~14 min during a static-train cell and
~3.5 h during an opd cell, so a naive "main log unchanged => hung" rule would kill a healthy run.

## 3. What it does — your 6 cells

Student is always a **base Qwen3-1.7B**. Your teacher is **Qwen3-1.7B** carrying each privilege.
2 privileges × 3 methods:

| method   | token positions come from            | target distribution comes from | policy |
|----------|--------------------------------------|--------------------------------|--------|
| `sft`    | the teacher's own privileged trace   | privileged teacher             | off    |
| `ladder` | the student's re-derivation          | privileged teacher             | off    |
| `opd`    | the student's own rollout            | privileged teacher             | on     |

`ladder` = DPS: the teacher's privileged trace is shown in-context to the student, the student
RE-DERIVES its own reasoning at temp 0.7, and we distill on the student's re-derivation tokens.

Privilege → flags (the script sets these; listed so you can verify the logs):

    gold   gen --privileged   train --tier 3     (teacher sees the gold FOL)
    base   gen (nothing)       train --hint opd   (teacher sees the BARE NL = the student prompt)

Your 6 registry cells:

    qwen3_1.7b_seeing_1.7b_gold_sft
    qwen3_1.7b_seeing_1.7b_gold_ladder
    qwen3_1.7b_seeing_1.7b_gold_opd
    qwen3_1.7b_seeing_1.7b_base_sft
    qwen3_1.7b_seeing_1.7b_base_ladder
    qwen3_1.7b_seeing_1.7b_base_opd

### ⚠️ Your 3 base cells run with `--teacher-temperature 1.0` (this is CORRECT — do not remove it)

Your teacher IS a 1.7B, i.e. the SAME model as the student. With the **base** privilege the teacher
prompt is byte-identical to the student prompt, so at init (LoRA B=0) teacher and student are the
same distribution and the forward-KL gradient is analytically ZERO — the cell would train on bf16
rounding noise only. The script detects this corner (base privilege AND self-teacher) and adds
`--teacher-temperature 1.0`, which divides the **teacher** logits only; student rollouts stay at 0.7.
You will see `scorerT=1.0` in the `train` banner for exactly your 3 base cells. inst3 (4B teacher) is
a genuinely different model from the student and never hits this — its base cells train normally.

Stages, in order:
- **0** — teacher traces: the 1.7B teacher generates 1200 traces for each privilege (gold with
  `--privileged`, base with no flag), temp 0.7, 8192 tokens, 8-way sharded. Pushed to
  `registry/.../traces/model_quality/qwen3_1.7b_<gold|base>privilege/`.
- **1** — DPS re-derivations: the 1.7B student re-derives having seen each teacher trace
  (`--hint ladder --author-traj <teacher trace>`). Pushed to
  `registry/.../traces/base_model_quality_after_seeing_traces/qwen3_1.7b_seeing_1.7b_with<priv>/`.
- **2** — train each cell: 400 steps, save every 50 => 8 checkpoints.
- **3** — eval every checkpoint on **ProofWriter-300** (in-domain), temp 0.7, **8 samples/problem**;
  reported accuracy is the MEAN over the 8. Peak checkpoint = argmax of that mean.
- **4** — peak checkpoint ONLY → the **OOD-transfer flip**: **ProverQA-300 + FOLIO-203**, same
  temp/samples. pass^4 also from the peak checkpoint. (This flip is REVERSED vs the ProverQA run:
  there ProverQA was in-domain and ProofWriter was the transfer set; here ProofWriter is in-domain
  and **ProverQA is the transfer set**. FOLIO stays OOD in both.)
- **5** — write `stats.json`, upload the 8 adapters + eval rollouts to the registry cell, delete the
  local checkpoint dir.

## 4. The protocol — do not change any of this

    budget            8192 tokens EVERYWHERE: trace gen, training completion, teacher KL, all evals
    prompt            BARE (BARE_STMT=1). The script exports it; do not unset it.
    training rows     ALL 1200 (--no-gold-filter). Rows whose trace is INCORRECT are kept on purpose:
                      dropping them would confound the comparison with teacher capability.
    objective         forward KL, beta 0.0
    clipping          OFF (--jsd-clip off => no per-token clamp at all)
    steps             400, save every 50, save-limit 20 => 8 checkpoints per cell
    effective batch   8 (bs 1 x grad-accum 1 x 8 processes)
    lr / LoRA         5e-6 / r64 alpha128, all linear projections
    temperatures      trace gen 0.7 | on-policy rollout 0.7 | eval 0.7
    eval              8 samples per problem, mean over the 8 == the "8-seed average".
                      Training happens ONCE. It is the EVAL that is repeated 8 times.
    peak selection    highest MEAN z3 accuracy on ProofWriter-300; ProverQA / FOLIO / pass^4 are
                      reported at THAT checkpoint only
    pass^4            unbiased C(c_i,4)/C(8,4) over the 8 samples, plus the literal
                      "first 4 samples all correct" form. Both land in stats.json.
    teacher temp      1.0 for YOUR 3 base cells ONLY (the degenerate-corner offset above); 0.7-implicit
                      everywhere else. Do not add or remove it by hand — the script decides.
    out of scope      vocab privilege; 4B/8B/14B/32B teachers; the 4B student. Do not run them.

The 8 eval samples are genuinely independent draws (vLLM `n=8` at T=0.7), not 8 copies of one seed.
Verify with `python3 check_nsample_distinct.py` if you want (`unique-per-prompt = [8,...]`).

## 5. Registry rules

- Registry is **`qwen3_proofwriter_indomain`** (NOT the ProverQA `qwen3_proverqa_newprompt`). Cells
  live at `registry/qwen3_proofwriter_indomain/checkpoint/<cell>/soft/seed1/` with `stats.json`,
  `checkpoints/checkpoint-*/`, `eval_rollouts/`. The tree is created on first ingest — nothing to
  pre-create.
- Ingest each cell as soon as its checkpoints exist — the script already does this; do not batch it
  to the end.
- Only ever touch the 6 cells listed above (all `seeing_1.7b_*`). Do NOT write to inst3's
  `seeing_4b_*` cells, and do NOT touch the ProverQA registry.
- Upload only adapters, eval rollouts, traces and stats.json. No logs, no optimizer state, no
  tokenizer copies.
- Checkpoints go to `/opt/dlami/nvme/ckpt_iclr_pw`, never to root (a full root wedges the box). The
  script deletes each local cell after it is on S3.
- Region is `eu-south-1` on every aws call.

## 6. When you are done

The script prints a compact `ProofWriter-native table (teacher=1.7B, student=1.7B)` with columns
**z3(PW) | pq(OOD) | FOLIO | pass^4** and ROWS = privilege/method. Post that table plus the contents
of `logs/iclr_pw_1.7b.failures`. If a cell failed, say which and why; do not silently drop it.

These numbers go into the ICLR submission. If anything looks wrong — a stage that skipped, a trace
with a high truncation rate, an accuracy that moves in a direction that makes no sense — stop and
report it instead of pressing on.
