# ProofWriter — teacher=8B hint table: inst2 = +∀-drop + +∀-scope (CD + OPCD)

GOAL: the **capable-teacher** PW hint table (Qwen3-**8B** teacher — a CLEAN teacher, avoids the 4B
truncation criticism) to test whether an instruction can match/beat gold in-domain on PW, and to
strengthen "OPCD transfers instructions better than CD" at a strong teacher. My box is doing
**+Unpars (`base_syntax`) + +Coref (`base_coref`)**; **you (inst2) do +∀-drop (`base_fadrop`) + +∀-scope
(`base_fascope`)** × {sft=CD, opd=OPCD} = **4 cells**:

`qwen3_1.7b_seeing_8b_{base_fadrop,base_fascope}_{sft,opd}` → registry **`qwen3_proofwriter_indomain`**.

Config is **identical to the existing PW cells** (BARE_STMT=1 / 8192 / temp 0.7 / 8-sample eval /
400-step save-50 / forward-KL β0 / LoRA r64-α128 all-linear / --no-gold-filter). Only `PW_PRIVS` and the
teacher (`8b`) differ. The 8B teacher is a DIFFERENT model from the 1.7B student, so it is NOT degenerate —
no teacher-temp offset. The runner auto-applies the **8B-opd memory guard (`--gpu-mem 0.25`)** so the
colocated frozen 8B teacher + vLLM rollout fit. OOD flip = ProverQA + FOLIO (computed; we use in-domain PW
+ the ProverQA-OOD number).

## Steps
```bash
cd /home/ubuntu/hantaoyu/opsd_autoformal
B=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal
# 1) pull canonical code (NVLS-fixed runner, 8b-opd guard, hints wired) + tie-fixed stats + data:
for f in run_iclr_table_pw.sh gen.py opsd_train.py opsd_core/proverqa_collator.py eval.py build_iclr_stats.py trace_stats.py; do
  aws s3 cp "$B/$f" "$f" --region eu-south-1
done
for d in proofwriter_gold_train.json proofwriter_gold_test.json proverqa_test.json folio_test.json; do
  aws s3 cp "$B/data/$d" "data/$d" --region eu-south-1
done
chmod +x run_iclr_table_pw.sh
# 2) sanity — hints map to "--hint base_*", 8b-opd guard + NVLS + tie-fix present, syntax OK:
bash -c 'source <(sed -n "57,58p" run_iclr_table_pw.sh); for h in base_fadrop base_fascope; do echo "$h -> $(genflag_for $h) | $(trainflag_for $h)"; done'
grep -q "8b) GMEM=\"--gpu-mem 0.25\"" run_iclr_table_pw.sh && echo "8b-opd guard OK"
grep -q NCCL_NVLS_ENABLE=0 run_iclr_table_pw.sh && echo "NVLS OK"
grep -q "per_step\[peak\] == per_step\[argmax\]" build_iclr_stats.py && echo "tie-fix OK"
bash -n run_iclr_table_pw.sh && echo "syntax OK"
# 3) NIC — runner hardcodes NCCL_SOCKET_IFNAME=enp71s0 (~line 63). Confirm; edit if different:
ip -o -4 addr show | awk '{print $2,$4}' | grep -v 127.0
# 4) all 8 GPUs free:
nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader
# 5) launch self-looping resumable driver — SFT (CD) first for both hints, THEN OPD (OPCD):
DRIVE='
CELLS="qwen3_1.7b_seeing_8b_base_fadrop_sft qwen3_1.7b_seeing_8b_base_fadrop_opd qwen3_1.7b_seeing_8b_base_fascope_sft qwen3_1.7b_seeing_8b_base_fascope_opd"
R=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_proofwriter_indomain/checkpoint
for iter in $(seq 1 40); do
  PW_PRIVS="base_fadrop base_fascope" ICLR_METHODS=sft bash run_iclr_table_pw.sh 8b
  PW_PRIVS="base_fadrop base_fascope" ICLR_METHODS=opd bash run_iclr_table_pw.sh 8b
  d=1; for c in $CELLS; do aws s3 ls "$R/$c/soft/seed1/checkpoints/" --recursive --region eu-south-1 2>/dev/null | grep -q adapter_model || d=0; done
  [ $d = 1 ] && { echo "ALL 4 PW-8b DONE"; break; }; sleep 20
done'
nohup bash -c "$DRIVE" > logs/pw_8b_hints_inst2.log 2>&1 &
tail -f logs/pw_8b_hints_inst2.log
```
Pace: STAGE-0 8B trace-gen ~45 min (shared by both hints), then the 2 SFT cells ~1.5 h each, and the 2
OPD cells are the slow leg (8B-teacher on-policy, ~5–6 h each) → both OPD done overnight. Done when all 4
`..._seeing_8b_base_{fadrop,fascope}_*` cells are in the registry.
