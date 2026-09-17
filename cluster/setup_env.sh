#!/bin/bash
# ============================================================
# cluster/setup_env.sh
# Run this ONCE after transferring the project to the cluster.
# Creates a virtualenv and installs all dependencies.
#
# Usage (from project root):
#   bash cluster/setup_env.sh
# ============================================================

set -euo pipefail

PROJECT_DIR="${AFRICOPA_ROOT}"
VENV_DIR="$PROJECT_DIR/venv"

echo "=============================================="
echo "AfriCOPA — Cluster Environment Setup"
echo "Project : $PROJECT_DIR"
echo "Venv    : $VENV_DIR"
echo "=============================================="

# ── Load cluster modules ──────────────────────────────────────
# Adjust module names to match what the cluster has installed.
# Run `module avail python` and `module avail cuda` to check.
module purge 2>/dev/null || true
module load python/3.10 2>/dev/null || module load Python/3.10 2>/dev/null || echo "No python module — using system python"
module load cuda/12.1   2>/dev/null || module load CUDA/12.1   2>/dev/null || echo "No cuda module — assuming CUDA is in PATH"

echo "Python: $(which python3)"
echo "CUDA  : $(nvcc --version 2>/dev/null | head -1 || echo 'nvcc not found — check PATH')"

# ── Create virtualenv ─────────────────────────────────────────
if [ ! -d "$VENV_DIR" ]; then
    python3 -m venv "$VENV_DIR"
    echo "Virtualenv created: $VENV_DIR"
else
    echo "Virtualenv already exists: $VENV_DIR"
fi

source "$VENV_DIR/bin/activate"
pip install --upgrade pip --quiet

# ── Install dependencies ──────────────────────────────────────
# Install PyTorch with CUDA 12.1 first (must match cluster CUDA version)
echo "Installing PyTorch (CUDA 12.1)..."
pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121 --quiet

echo "Installing project dependencies..."
pip install -r "$PROJECT_DIR/requirements.txt" --quiet

# ── Verify GPU visibility ─────────────────────────────────────
echo ""
echo "GPU check:"
python3 -c "
import torch
print(f'  PyTorch version : {torch.__version__}')
print(f'  CUDA available  : {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  GPU name        : {torch.cuda.get_device_name(0)}')
    print(f'  VRAM            : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
"

echo ""
echo "Setup complete. Activate with:"
echo "  source $VENV_DIR/bin/activate"
