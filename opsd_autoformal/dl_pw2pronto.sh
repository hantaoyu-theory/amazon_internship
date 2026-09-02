#!/bin/bash
# Stage A: download peak-in-domain adapters for the 42 ProverQA cells -> /opt/dlami/nvme/pw2pronto/<cell>/
set -u
export AWS_DEFAULT_REGION=eu-south-1
REG=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_proofwriter_indomain
DST=/opt/dlami/nvme/pw2pronto
mkdir -p "$DST/logs"
PEAKS="$DST/peaks.tsv"
: > "$PEAKS"; : > "$DST/logs/dl.ok"; : > "$DST/logs/dl.err"

TEACHERS="${TEACHERS:-1.7b 4b 8b}"
PRIVS="base gold base_syntax base_xor base_fadrop base_fascope base_coref"
METHODS="${METHODS:-opd}"

dl() {
  local cell=$1
  local sp="$REG/checkpoint/$cell/soft/seed1"
  local peak
  peak=$(aws s3 cp "$sp/stats.json" - --region eu-south-1 2>/dev/null | \
         python3 -c "import json,sys;print(json.load(sys.stdin)['peak_step'])" 2>/dev/null)
  if [ -z "$peak" ]; then echo "NOPEAK $cell" >> "$DST/logs/dl.err"; return; fi
  printf '%s\t%s\n' "$cell" "$peak" >> "$PEAKS"
  mkdir -p "$DST/$cell"
  aws s3 cp "$sp/checkpoints/checkpoint-$peak/" "$DST/$cell/" --recursive --region eu-south-1 \
    --exclude "*" --include "adapter_model.safetensors" --include "adapter_config.json" --only-show-errors
  if [ -s "$DST/$cell/adapter_model.safetensors" ] && [ -s "$DST/$cell/adapter_config.json" ]; then
    echo "OK $cell peak=$peak" >> "$DST/logs/dl.ok"
  else
    echo "MISSING_FILES $cell peak=$peak" >> "$DST/logs/dl.err"
  fi
}

i=0
for T in $TEACHERS; do for PRIV in $PRIVS; do for M in $METHODS; do
  dl "qwen3_1.7b_seeing_${T}_${PRIV}_${M}" &
  i=$((i+1)); [ $((i%12)) -eq 0 ] && wait
done; done; done
wait
echo "DOWNLOAD DONE: $(wc -l < "$PEAKS") peaks; ok=$(wc -l < "$DST/logs/dl.ok") err=$(wc -l < "$DST/logs/dl.err")"
