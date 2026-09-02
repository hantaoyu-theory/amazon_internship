#!/bin/bash
set -u; cd /home/ubuntu/hantaoyu/opsd_autoformal
VENV=/home/ubuntu/hantaoyu/.venv
export PATH=$VENV/bin:$PATH HF_HOME=/opt/dlami/nvme/hf BARE_STMT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TRAIN=data/prontoqa_train.json; MODEL=Qwen/Qwen3-4B; OUT=results/teach_pronto_4b_base_verbatim.jsonl
LOG=logs/verbatim_4b_pronto.log
{
echo "===== gen 4b base_verbatim ProntoQA teacher trace (8-way shards, 8192) $(date) ====="
pids=()
for i in $(seq 0 7); do
  CUDA_VISIBLE_DEVICES=$i $VENV/bin/python gen.py --model $MODEL --data $TRAIN --n 1200 \
    --shard $i/8 --seed $i --hint base_verbatim --max-new 8192 --temperature 0.7 --tp 1 --gpu-mem 0.9 \
    --out ${OUT%.jsonl}.shard$i.jsonl > logs/gen_verbatim_4b.shard$i.log 2>&1 & pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
cat ${OUT%.jsonl}.shard*.jsonl > $OUT 2>/dev/null; rm -f ${OUT%.jsonl}.shard*.jsonl
n=$(wc -l < $OUT 2>/dev/null || echo 0); echo "gen rc=$rc rows=$n $(date)"
[ "$n" -ge 1200 ] || { echo "GEN INCOMPLETE"; exit 1; }
$VENV/bin/python trace_stats.py --traj $OUT --model $MODEL --max-new 8192 --out results/verbatim_4b_stats.json
$VENV/bin/python -c "import json;s=json.load(open('results/verbatim_4b_stats.json'));print(f\"RESULT base_verbatim 4b teacher (z3): acc={s['answer_correct_pct']} trunc={s['truncated_pct']}\")"
echo "===== DONE $(date) ====="
} >> $LOG 2>&1
