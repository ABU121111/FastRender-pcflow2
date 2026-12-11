#!/usr/bin/env bash
# All paths default to the project-local environment and configuration.
set -euo pipefail
project_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_root"
default_python=python
if [[ -x .venv/bin/python ]]; then
  default_python="$project_root/.venv/bin/python"
fi
python_bin="${PYTHON:-$default_python}"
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
  resume)
    case "${2:-}" in
      short|full) stages=("$2"); extra=(--resume); mode=train ;;
      *) echo 'Usage: train_pcflow_curriculum.sh resume short|full' >&2; exit 2 ;;
    esac
    ;;
  preflight) stages=("${2:-full}"); extra=(--steps "${3:-2}") ;;
  *) echo 'Expected train, resume short|full, or preflight [short|full] [steps]' >&2; exit 2 ;;
esac
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR" "$TORCH_HOME" "$HF_HOME"
for stage in "${stages[@]}"; do
  (
    if [[ "$stage" == full ]]; then
      export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
      export FASTRENDER_DEVICE_MEMORY_GIB="${FASTRENDER_DEVICE_MEMORY_GIB:-78}"
      export FASTRENDER_CUDA_RESERVE_GIB="${FASTRENDER_CUDA_RESERVE_GIB:-4.5}"
      export FASTRENDER_OPTIMIZER_CPU_STATES="${FASTRENDER_OPTIMIZER_CPU_STATES:-1}"
      export FASTRENDER_SCHEDULE_LATENTS="${FASTRENDER_SCHEDULE_LATENTS:-1}"
      export FASTRENDER_CUDNN_FORWARD_TUNE="${FASTRENDER_CUDNN_FORWARD_TUNE:-1}"
    fi
    "$python_bin" -m torch.distributed.run --nnodes=1 --node_rank=0 --nproc_per_node=8 \
      --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" --max_restarts=0 \
      train_large.py --config "$config" "$mode" --stage "$stage" "${extra[@]}"
  )
done
