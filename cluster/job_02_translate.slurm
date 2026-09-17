#!/bin/bash
#SBATCH --job-name=africopa_02_translate
#SBATCH --output=${AFRICOPA_ROOT}/logs/02_translate_%j.out
#SBATCH --error=${AFRICOPA_ROOT}/logs/02_translate_%j.err
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:h100:1
#SBATCH --time=03:00:00
#SBATCH --dependency=afterok:${DEP_JOB_01:-}

# ── Translation of all 6 languages via NLLB-200 ───────────────
# Expected runtime on H100: ~45 min for all 6 languages
# (500 items × 3 fields × 6 languages, batch_size=16, beams=5)

set -euo pipefail

PROJECT="${AFRICOPA_ROOT}"
source "$PROJECT/venv/bin/activate"
cd "$PROJECT"
mkdir -p logs

# Log GPU info
echo "[$(date)] Node: $SLURMD_NODENAME"
echo "[$(date)] GPU:"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo "[$(date)] Step 2: NLLB-200 translation (all languages)"
python scripts/02_translate_nllb.py --config config.yaml --resume
echo "[$(date)] Done."
