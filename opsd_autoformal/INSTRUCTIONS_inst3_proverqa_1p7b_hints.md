# ProverQA — teacher=1.7B error-instruction hints (capability-free CD vs OPCD)

GOAL: fill the **teacher=1.7B** hint-privilege columns on ProverQA — the capability-free version of the
+Unpars/+∀-drop/+∀-scope/+Coref table (at teacher=1.7B the teacher = the student, so **capability cannot
transfer, only the formatting instruction can**). 4 privileges × {sft=CD, opd=OPCD} = **8 cells**:

`qwen3_1.7b_seeing_1.7b_{base_syntax, base_fadrop, base_fascope, base_coref}_{sft, opd}`
→ registry **`qwen3_proverqa_newprompt`**.
(+XOR = `base_xor`, +Gold = `gold`, and `base` already exist at 1.7B — the table completes with these 4.)

Config is **identical to the existing teacher=4B hint cells** (BARE_STMT=1 / 8192 / temp 0.7 / 8-sample eval /
400-step save-50 / forward-KL β0 / LoRA r64-α128 all-linear / --no-gold-filter). The **only** difference is
`ICLR_TEACHERS=1.7b`. Note: `base_*` hints are NON-degenerate at 1.7B (the hint makes the teacher a distinct
distribution from the bare student), so the runner correctly applies **no** teacher-temp offset to them.

## Steps
```bash
cd /home/ubuntu/hantaoyu/opsd_autoformal
B=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal
# 1) pull canonical code — run_iclr_table.sh (NVLS-fixed) + build_iclr_stats.py (tie-break-fixed) + data:
for f in run_iclr_table.sh gen.py opsd_train.py opsd_core/proverqa_collator.py eval.py build_iclr_stats.py trace_stats.py; do
  aws s3 cp "$B/$f" "$f" --region eu-south-1
done
for d in proverqa_train.json proverqa_test.json proofwriter_gold_test.json folio_test.json; do
  aws s3 cp "$B/data/$d" "data/$d" --region eu-south-1
done
chmod +x run_iclr_table.sh
# 2) sanity — each hint must map to "--hint base_*", NVLS fix present, syntax OK:
for P in base_syntax base_fadrop base_fascope base_coref; do grep -E "^  $P\)" run_iclr_table.sh; done
grep -q NCCL_NVLS_ENABLE=0 run_iclr_table.sh && echo "NVLS fix OK" || echo "!! NVLS MISSING"
grep -q "per_step\[peak\] == per_step\[argmax\]" build_iclr_stats.py && echo "tie-fix OK" || echo "!! tie-fix MISSING"
bash -n run_iclr_table.sh && echo "syntax OK"
# 3) NIC — runner hardcodes NCCL_SOCKET_IFNAME=enp71s0 (~line 70). Confirm yours matches; edit if not:
ip -o -4 addr show | awk '{print $2,$4}' | grep -v 127.0
# 4) all 8 GPUs free:
nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader
# 5) Launch self-looping resumable driver — SFT (CD) first for all 4 hints, THEN OPD (OPCD).
#    It retries any missing cell each pass (done cells auto-skip) and stops when all 8 are in the registry.
DRIVE='
CELLS="qwen3_1.7b_seeing_1.7b_base_syntax_sft qwen3_1.7b_seeing_1.7b_base_syntax_opd qwen3_1.7b_seeing_1.7b_base_fadrop_sft qwen3_1.7b_seeing_1.7b_base_fadrop_opd qwen3_1.7b_seeing_1.7b_base_fascope_sft qwen3_1.7b_seeing_1.7b_base_fascope_opd qwen3_1.7b_seeing_1.7b_base_coref_sft qwen3_1.7b_seeing_1.7b_base_coref_opd"
R=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_proverqa_newprompt/checkpoint
for iter in $(seq 1 40); do
  for P in base_syntax base_fadrop base_fascope base_coref; do ICLR_TEACHERS=1.7b ICLR_METHODS=sft bash run_iclr_table.sh "$P"; done
  for P in base_syntax base_fadrop base_fascope base_coref; do ICLR_TEACHERS=1.7b ICLR_METHODS=opd bash run_iclr_table.sh "$P"; done
  d=1; for c in $CELLS; do aws s3 ls "$R/$c/soft/seed1/checkpoints/" --recursive --region eu-south-1 2>/dev/null | grep -q adapter_model || d=0; done
  [ $d = 1 ] && { echo "ALL 8 CELLS DONE"; break; }
  echo "iter $iter: some cells still missing, retrying incomplete ones"; sleep 20
done'
nohup bash -c "$DRIVE" > logs/proverqa_1p7b_hints.log 2>&1 &
echo "launched pid $!"
# 6) watch:
tail -f logs/proverqa_1p7b_hints.log
```
Done when all 8 cells appear:
`aws s3 ls $B/registry/qwen3_proverqa_newprompt/checkpoint/ --region eu-south-1 | grep seeing_1.7b_base_`

The final table (teacher=1.7B, pass⁴ improvement over base) = pass⁴(priv) − pass⁴(base), for CD and OPCD,
using these 4 hints + the existing `base_xor` and `gold`. base at 1.7B = CD 22.7 / OPCD 19.7 pass⁴.
