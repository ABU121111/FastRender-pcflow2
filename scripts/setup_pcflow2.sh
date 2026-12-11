#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

case "${1:-}" in
  -h|--help) echo 'Usage: bash scripts/setup_pcflow2.sh [--check]'; exit 0 ;;
  --check) exec .venv/bin/python scripts/prepare_pcflow2_assets.py --check ;;
  '') ;;
  *) echo 'Expected --check or no argument' >&2; exit 2 ;;
esac

bootstrap="${PYTHON_BIN:-python3.12}"
export PIP_INDEX_URL="${PIP_INDEX_URL:-https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple}"
torch_index="${TORCH_INDEX_URL:-https://mirrors.nju.edu.cn/pytorch/whl/cu128}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"

"$bootstrap" -c 'import sys; assert sys.platform == "linux" and sys.version_info[:2] == (3, 12), "Use Linux and Python 3.12"'
if [[ ! -x .venv/bin/python ]]; then
  "$bootstrap" -m venv .venv
fi
python=.venv/bin/python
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
