# ProntoQA — teacher=4B hint runs: inst2 = +∀-drop + +Coref (CD + OPCD)

GOAL: test the two DOMINANT ProntoQA error types as instruction privileges — **+∀-drop (`base_fadrop`)**
and **+Coref-split (`base_coref`)** — at teacher **Qwen3-4B**, methods **CD (sft) + OPCD (opd)** = **4 cells**:

`qwen3_1.7b_seeing_4b_{base_fadrop,base_coref}_{sft,opd}` → registry **`qwen3_prontoqa_indomain`**.

Config is IDENTICAL to the ProntoQA main-table runs (BARE_STMT=1 / **8192** / temp 0.7 / 8-sample eval /
400-step save-50 / forward-KL β0 / LoRA r64-α128 all-linear / --no-gold-filter). Only `PRONTO_PRIVS`
differs. Teacher=4B ≠ the 1.7B student, so NOT degenerate (no teacher-temp offset). OOD flip = ProverQA +
ProofWriter (FOLIO dropped). Budget stays **8192** (this is Qwen3, not OLMo — no thinking-always-on blowup).

The runner now wires these hints (I just added `base_fadrop`/`base_coref` to `genflag_for`/`trainflag_for`;
before it only had `base_xor`). `opsd_train.py` already supports them. **Pull the updated files from S3.**

## Steps
```bash
cd /home/ubuntu/hantaoyu/opsd_autoformal
B=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal
# 1) pull updated runner (hints wired) + canonical code + data:
for f in run_iclr_table_pronto.sh gen.py opsd_train.py opsd_core/proverqa_collator.py eval.py build_iclr_stats.py trace_stats.py; do
  aws s3 cp "$B/$f" "$f" --region eu-south-1
done
for d in prontoqa_train.json prontoqa_test.json proverqa_test.json proofwriter_gold_test.json; do
  aws s3 cp "$B/data/$d" "data/$d" --region eu-south-1
done
chmod +x run_iclr_table_pronto.sh
# 2) sanity: hints map to --hint, opsd_train accepts them, syntax OK:
bash -c 'source <(sed -n "57,58p" run_iclr_table_pronto.sh); for h in base_fadrop base_coref; do echo "$h -> $(genflag_for $h) | $(trainflag_for $h)"; done'
grep -q "per_step\[peak\] == per_step\[argmax\]" build_iclr_stats.py && echo "tie-fix OK"
bash -n run_iclr_table_pronto.sh && echo "syntax OK"
# 3) NIC (runner hardcodes NCCL_SOCKET_IFNAME=enp71s0 — confirm/edit) + 8 GPUs free:
ip -o -4 addr show | awk '{print $2,$4}' | grep -v 127.0; nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader
# 4) self-looping resumable driver — SFT (CD) first for both hints, THEN OPD (OPCD):
DRIVE='
CELLS="qwen3_1.7b_seeing_4b_base_fadrop_sft qwen3_1.7b_seeing_4b_base_fadrop_opd qwen3_1.7b_seeing_4b_base_coref_sft qwen3_1.7b_seeing_4b_base_coref_opd"
R=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_prontoqa_indomain/checkpoint
for iter in $(seq 1 40); do
  PRONTO_PRIVS="base_fadrop base_coref" ICLR_METHODS=sft bash run_iclr_table_pronto.sh 4b
  PRONTO_PRIVS="base_fadrop base_coref" ICLR_METHODS=opd bash run_iclr_table_pronto.sh 4b
  d=1; for c in $CELLS; do aws s3 ls "$R/$c/soft/seed1/checkpoints/" --recursive --region eu-south-1 2>/dev/null | grep -q adapter_model || d=0; done
  [ $d = 1 ] && { echo "ALL 4 PRONTO-4b HINT CELLS DONE"; break; }; sleep 20
done'
nohup bash -c "$DRIVE" > logs/pronto_4b_hints_inst2.log 2>&1 &
tail -f logs/pronto_4b_hints_inst2.log
```
Pace: STAGE-0 4B trace-gen (~30–45 min, shared) → 2 SFT cells (~1–1.5 h each, eval-bound) → 2 OPD cells
(~5–6 h each, on-policy) → both OPD done overnight. Done when all 4 cells are in the registry.
Then Vampire-score to see if ∀-drop / Coref (ProntoQA's dominant errors) transfer, CD vs OPCD.
