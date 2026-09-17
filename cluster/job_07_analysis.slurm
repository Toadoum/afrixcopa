#!/bin/bash
#SBATCH --job-name=africopa_07_analysis
#SBATCH --output=${AFRICOPA_ROOT}/logs/07_analysis_%j.out
#SBATCH --error=${AFRICOPA_ROOT}/logs/07_analysis_%j.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --dependency=afterok:${DEP_JOB_06:-}

# ── Statistical analysis and paper plots ──────────────────────
# Pure Python/numpy/matplotlib — no GPU needed.

set -euo pipefail

PROJECT="${AFRICOPA_ROOT}"
source "$PROJECT/venv/bin/activate"
cd "$PROJECT"
mkdir -p logs

# Use non-interactive matplotlib backend (no display on cluster)
export MPLBACKEND=Agg

echo "[$(date)] Step 7: Statistical analysis and plots"
python scripts/07_analysis.py --config config.yaml

echo "[$(date)] Done. Results in outputs/results/ and outputs/plots/"
echo ""
echo "Key outputs:"
echo "  outputs/results/accuracy_summary.csv"
echo "  outputs/results/hallucination_summary.csv"
echo "  outputs/results/main_results_table.tex"
echo "  outputs/plots/*.pdf"
