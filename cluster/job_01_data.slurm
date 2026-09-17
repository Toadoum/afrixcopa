#!/bin/bash
#SBATCH --job-name=africopa_01_data
#SBATCH --output=${AFRICOPA_ROOT}/logs/01_data_%j.out
#SBATCH --error=${AFRICOPA_ROOT}/logs/01_data_%j.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00

# ── No GPU needed for this step ───────────────────────────────
# Just loads pre-downloaded XCOPA from disk and writes JSONL files.

set -euo pipefail

PROJECT="${AFRICOPA_ROOT}"
source "$PROJECT/venv/bin/activate"
cd "$PROJECT"
mkdir -p logs

echo "[$(date)] Step 1: Prepare XCOPA data"
python scripts/01_download_xcopa.py --config config.yaml
echo "[$(date)] Done."
