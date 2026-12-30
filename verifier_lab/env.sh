# Source this file from Bash in a checkout or a separate reproduction directory.
cd "$(dirname "${BASH_SOURCE[0]}")" || return 1
if [[ -f .venv/bin/activate ]]; then
    source .venv/bin/activate
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export WANDB_MODE="${WANDB_MODE:-disabled}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
