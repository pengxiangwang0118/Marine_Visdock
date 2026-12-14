#!/usr/bin/env bash
# One-shot Linux bootstrap script for Google Cloud VM (Ubuntu 22.04 LTS)
# Usage:
#   bash retrain_kit/gcp_bootstrap.sh           # Default: CPU-only PyTorch (recommended for c3/n2 high-vCPU VMs)
#   bash retrain_kit/gcp_bootstrap.sh --cuda    # Optional: CUDA PyTorch if running on a GPU VM

set -euo pipefail

MODE="cpu"
if [[ "${1:-}" == "--cuda" ]]; then
  MODE="cuda"
fi

echo "[1/5] Installing OS packages for headless MuJoCo + tmux..."
sudo apt-get update -qq
sudo apt-get install -y -qq \
  python3 python3-venv python3-pip python3-dev build-essential \
  git tmux htop curl ca-certificates \
  libgl1 libosmesa6 libglfw3 libglew2.2 ffmpeg

PY_BIN="$(command -v python3)"
PY_VER="$("${PY_BIN}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
echo "[INFO] Detected system Python: ${PY_BIN} (${PY_VER})"

# Ensure Python >= 3.10 (Ubuntu 22.04 ships with Python 3.10.12 by default)
"${PY_BIN}" -c 'import sys; assert sys.version_info >= (3, 10), f"Need Python >=3.10, got {sys.version}"'

echo "[2/5] Creating virtual environment at ./.venv..."
if [[ ! -d ".venv" ]]; then
  "${PY_BIN}" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip wheel setuptools

echo "[3/5] Installing PyTorch (${MODE})..."
if [[ "${MODE}" == "cpu" ]]; then
  pip install torch --index-url https://download.pytorch.org/whl/cpu
else
  pip install torch
fi

echo "[4/5] Installing Marine_Visdock and dev dependencies..."
pip install -e ".[dev]"

echo "[5/5] Running headless verification (MUJOCO_GL=osmesa + pytest)..."
export MUJOCO_GL=osmesa
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

python -c "import torch, mujoco, marine_visdock; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| MuJoCo:', mujoco.__version__)"
pytest -q -k "not test_legacy_v3_v5_calm_checkpoints_backward_compat"

echo ""
echo "[BOOTSTRAP OK] Environment is ready!"
echo "Next steps:"
echo "  source .venv/bin/activate"
echo "  python retrain_kit/run_multiseed_parallel.py --preset cloud_ab_aux --seeds 42,43,44 --max-parallel 6 --device ${MODE} --out-root runs/retrain_gcp --dry-run"
