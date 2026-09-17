#!/bin/bash
#SBATCH --job-name=africopa_05_eval_MODEL_KEY
#SBATCH --output=${AFRICOPA_ROOT}/logs/05_eval_MODEL_KEY_%j.out
#SBATCH --error=${AFRICOPA_ROOT}/logs/05_eval_MODEL_KEY_%j.err
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:h100:1
#SBATCH --time=04:00:00
#SBATCH --dependency=afterok:${DEP_JOB_04:-}

# ── LLM Evaluation: MODEL_KEY ──────────────────────────────────
# Evaluates one model across all 6 languages, 0-shot and 3-shot.
# Separate job per model so one failure doesn't block the others.
#
# This is a template — the submit.sh script generates one copy
# per model key (mistral, aya_8b, mt0_xl, afrollama, xglm).

set -euo pipefail

MODEL_KEY="MODEL_KEY"   # replaced by submit.sh
PROJECT="${AFRICOPA_ROOT}"
source "$PROJECT/venv/bin/activate"
cd "$PROJECT"
mkdir -p logs

echo "[$(date)] Node: $SLURMD_NODENAME"
echo "[$(date)] Model: $MODEL_KEY"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader

echo "[$(date)] Step 5: LLM evaluation — $MODEL_KEY (0-shot + 3-shot, all languages)"
python scripts/05_evaluate_llms.py \
    --config config.yaml \
    --model "$MODEL_KEY"

echo "[$(date)] Done: $MODEL_KEY"
