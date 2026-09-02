#!/bin/bash
# Push local opsd_autoformal -> S3, uploading ONLY new/changed files (aws s3 sync auto-diffs).
# Run anytime: ./push_s3.sh           (code+results+logs only, fast)
#              ./push_s3.sh --ckpts   (also sync the 48G+ checkpoints, slower)
set -u
B=socrates-ml-pillar; R=eu-south-1; PRE=hantaoyu/opsd_autoformal
cd /home/ubuntu/hantaoyu/opsd_autoformal

echo "[push] code + results + logs (skips checkpoints symlink + pycache + inbox drop-zone)..."
# inbox/ is the helper-instances' write zone (they upload there); instance 1 never overwrites it
# via the routine push — pull it explicitly with ./pull_inbox.sh and promote into results/.
aws s3 sync . "s3://$B/$PRE" --region $R --no-follow-symlinks \
  --exclude "__pycache__/*" --exclude "*/__pycache__/*" --exclude "*.pyc" \
  --exclude "checkpoints/*" --exclude "inbox/*" | tail -3

if [ "${1:-}" = "--ckpts" ]; then
  echo "[push] checkpoints (48G+, only changed shards re-upload)..."
  aws s3 sync /opt/dlami/nvme/opsd_autoformal_ckpts "s3://$B/$PRE/checkpoints" --region $R | tail -3
fi
echo "[push] done -> s3://$B/$PRE/"
