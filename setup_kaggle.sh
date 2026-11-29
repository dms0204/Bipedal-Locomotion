#!/usr/bin/env bash
# ==============================================================================
# Setup script for Kaggle Notebooks with Dual NVIDIA Tesla T4 GPUs
# Project: Temporal Context for Adaptive Humanoid Locomotion (Unitree G1)
#
# Installs the pinned versions in requirements-lock.txt and verifies them.
# Usage (from any directory): bash setup_kaggle.sh
# ==============================================================================

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

echo "=================================================================="
echo " Starting Kaggle Dual-T4 Setup for Unitree G1 Locomotion & MJX"
echo " Date: $(date)"
echo " Host: $(uname -a)"
echo "=================================================================="

# 1. Verify NVIDIA GPUs
if ! command -v nvidia-smi &> /dev/null; then
    echo "[-] ERROR: nvidia-smi not found. Ensure GPU accelerator is enabled in Kaggle Settings!"
    exit 1
fi

echo "[+] Detecting GPUs via nvidia-smi:"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader

# 2. JAX / XLA settings for the checks below.
# These apply only to processes started by this script. They do NOT carry over to
# later notebook cells: set them there with os.environ (see KAGGLE_GUIDE.md).
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
export TF_FORCE_GPU_ALLOW_GROWTH=true
export JAX_PLATFORMS=cuda,cpu

# 3. Install the pinned environment
echo "[+] Python: $(python --version)"
echo "[+] Installing pinned packages from requirements-lock.txt..."
# A CUDA 13 JAX plugin left in the base image would not match the pinned JAX.
python -m pip uninstall --yes --quiet jax-cuda13-plugin jax-cuda13-pjrt
python -m pip install --quiet -r requirements-lock.txt

# 4. Verify versions, MJX, the G1 task registry and both GPUs
echo "[+] Verifying the environment..."
python scripts/check_env.py --require-gpus 2

# 5. Run the unit tests
echo "[+] Running tests..."
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q

echo "[+] Kaggle environment setup completed successfully!"
