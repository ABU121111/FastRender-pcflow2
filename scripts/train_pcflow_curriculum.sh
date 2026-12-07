#!/usr/bin/env bash
# Activate your Python environment first. All defaults are project-relative.
set -euo pipefail
project_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_root"
python_bin="${PYTHON:-python}"
config="${CONFIG:-configs/train_magpie_large_pcflow_b32.json}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export TMPDIR="${TMPDIR:-$project_root/.cache/tmp}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$project_root/.cache}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$XDG_CACHE_HOME/cuda}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$XDG_CACHE_HOME/triton}"
export TORCH_HOME="${TORCH_HOME:-$XDG_CACHE_HOME/torch}"
export HF_HOME="${HF_HOME:-$XDG_CACHE_HOME/huggingface}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}" MASTER_PORT="${MASTER_PORT:-29633}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export TOKENIZERS_PARALLELISM=false DIFFSYNTH_SKIP_DOWNLOAD=True
mode="${1:-train}"
case "$mode" in
  train) stages=(short full); extra=() ;;
  preflight) stages=("${2:-full}"); extra=(--steps "${3:-2}") ;;
  *) echo 'Expected train or preflight [short|full] [steps]' >&2; exit 2 ;;
esac
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR" "$TORCH_HOME" "$HF_HOME"
for stage in "${stages[@]}"; do
  "$python_bin" -m torch.distributed.run --nnodes=1 --node_rank=0 --nproc_per_node=8 \
    --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" --max_restarts=0 \
    train_large.py --config "$config" "$mode" --stage "$stage" "${extra[@]}"
done
