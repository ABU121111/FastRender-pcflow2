#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

case "${1:-}" in
  -h|--help) echo 'Usage: bash scripts/setup_pcflow2.sh [--check]'; exit 0 ;;
  --check) exec .venv/bin/python scripts/prepare_pcflow2_assets.py --check ;;
  '') ;;
  *) echo 'Expected --check or no argument' >&2; exit 2 ;;
esac

export PIP_INDEX_URL="${PIP_INDEX_URL:-https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple}"
torch_index="${TORCH_INDEX_URL:-https://mirrors.nju.edu.cn/pytorch/whl/cu128}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"

python=.venv/bin/python
is_python312() {
  "$1" -c 'import sys; sys.exit(sys.platform != "linux" or sys.version_info[:2] != (3, 12))' 2>/dev/null
}

if [[ ! -x "$python" ]]; then
  if [[ -n "${PYTHON_BIN:-}" ]]; then
    if ! is_python312 "$PYTHON_BIN"; then
      echo "PYTHON_BIN must point to a working Linux Python 3.12: $PYTHON_BIN" >&2
      exit 1
    fi
    "$PYTHON_BIN" -m venv .venv
  elif command -v python3.12 >/dev/null && is_python312 python3.12; then
    python3.12 -m venv .venv
  elif command -v python >/dev/null && is_python312 python; then
    python -m venv .venv
  elif command -v conda >/dev/null; then
    conda_channel="${PCFLOW2_CONDA_CHANNEL:-https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge}"
    echo "Creating project-local Python 3.12 environment with Conda."
    conda create --yes --prefix "$PWD/.venv" --override-channels --channel "$conda_channel" 'python=3.12' pip
  else
    echo 'Python 3.12 was not found. Install Python 3.12 with venv, or make conda available, then rerun this script.' >&2
    exit 1
  fi
fi
if ! is_python312 "$python"; then
  echo 'The existing .venv must contain Linux Python 3.12. Point PYTHON_BIN at a compatible interpreter and move the old environment before retrying.' >&2
  exit 1
fi
"$python" -m pip install --upgrade pip
"$python" -m pip install --extra-index-url "$torch_index" 'torch==2.10.0+cu128' 'torchvision==0.25.0+cu128'
# Use the same pinned DiffSynth commit regardless of the package mirror.
diffsynth_git="${DIFFSYNTH_GIT_URL:-https://gitcode.com/modelscope/DiffSynth-Studio.git}"
if ! "$python" -m pip install -r <(sed "s|https://github.com/modelscope/DiffSynth-Studio.git|$diffsynth_git|" requirements.txt); then
  echo 'Mirror dependency install failed; retrying the pinned upstream requirements.' >&2
  "$python" -m pip install -r requirements.txt
fi
"$python" -m pip check
"$python" scripts/prepare_pcflow2_assets.py
"$python" prompt_rewrite.py --config configs/train_magpie_large_pcflow_b32.json
"$python" scripts/prepare_pcflow2_assets.py --check
