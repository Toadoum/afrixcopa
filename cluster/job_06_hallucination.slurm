#!/bin/bash
#SBATCH --job-name=africopa_06_hallucination
#SBATCH --output=${AFRICOPA_ROOT}/logs/06_hallucination_%j.out
#SBATCH --error=${AFRICOPA_ROOT}/logs/06_hallucination_%j.err
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:h100:1
#SBATCH --time=06:00:00
#SBATCH --dependency=afterok:${DEP_EVAL_JOBS:-}

# ── Causal hallucination detection ────────────────────────────
# Runs CoT + re-prompt pass for all models × all languages.
# Depends on ALL step-5 eval jobs finishing first.

set -euo pipefail

PROJECT="${AFRICOPA_ROOT}"
source "$PROJECT/venv/bin/activate"
cd "$PROJECT"
mkdir -p logs

echo "[$(date)] Node: $SLURMD_NODENAME"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo "[$(date)] Step 6: Causal hallucination detection (all models × all languages)"
python scripts/06_hallucination.py --config config.yaml

echo "[$(date)] Done."
