#!/bin/bash
#SBATCH --job-name=africopa_03_04_quality
#SBATCH --output=${AFRICOPA_ROOT}/logs/03_04_quality_%j.out
#SBATCH --error=${AFRICOPA_ROOT}/logs/03_04_quality_%j.err
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:h100:1
#SBATCH --time=02:00:00
#SBATCH --dependency=afterok:${DEP_JOB_02:-}

# ── MT quality (ChrF++, COMET) + round-trip consistency filter ─
# Both steps reuse the NLLB model already in the models/ cache.
# Running them in the same job saves one model load.

set -euo pipefail

PROJECT="${AFRICOPA_ROOT}"
source "$PROJECT/venv/bin/activate"
cd "$PROJECT"
mkdir -p logs

echo "[$(date)] Node: $SLURMD_NODENAME"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo "[$(date)] Step 3: MT quality scoring (ChrF++, COMET)"
python scripts/03_mt_quality.py --config config.yaml

echo "[$(date)] Step 4: Consistency filter (round-trip)"
python scripts/04_consistency_filter.py --config config.yaml

echo "[$(date)] Done."
