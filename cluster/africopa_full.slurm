#!/bin/bash
#SBATCH --job-name=africopa_full
#SBATCH --gres=gpu:2
#SBATCH --partition=quad_rtx_8000
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# ============================================================
# AfriCOPA full pipeline — single SLURM job, steps 2-7
# Resume from any step with: sbatch --export=FROM_STEP=N africopa_full.slurm
# ============================================================

echo "=================================================="
echo "AfriCOPA pipeline — $(date)"
echo "Job ID : ${SLURM_JOB_ID}"
echo "Node   : ${SLURMD_NODENAME}"
echo "=================================================="

# Activate venv (adjust path for your cluster)
source ~/.bashrc
source ~/venv_ex/bin/activate

# Avoid OOM and tokenizer parallelism warnings
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export MPLBACKEND=Agg

PROJECT="${SLURM_SUBMIT_DIR}"
CONFIG="${PROJECT}/config_cluster.yaml"
FROM_STEP="${FROM_STEP:-2}"

cd "$PROJECT"
mkdir -p logs outputs/translations outputs/scores outputs/results outputs/plots

echo "From step : ${FROM_STEP}"
echo "=================================================="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python3 -c "
import torch
print(f'PyTorch : {torch.__version__}')
print(f'GPU     : {torch.cuda.get_device_name(0)}')
print(f'VRAM    : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB')
"

# Step runner with proper error propagation
run_step() {
    local num=$1 name=$2
    shift 2
    if [[ "$num" -lt "$FROM_STEP" ]]; then
        echo "[SKIP] Step $num: $name"
        return 0
    fi
    echo ""
    echo "=== [START] Step $num: $name — $(date) ==="
    if ! "$@"; then
        echo ""
        echo "!!! [FAIL] Step $num: $name failed — stopping pipeline !!!"
        echo "    Check error log: logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.err"
        exit 1
    fi
    echo "=== [DONE]  Step $num: $name — $(date) ==="
}

run_step 2 "NLLB-200 translation" \
    python scripts/02_translate_nllb.py --config "$CONFIG" --resume

run_step 3 "MT quality scoring (ChrF++, COMET)" \
    python scripts/03_mt_quality.py --config "$CONFIG"

run_step 4 "Consistency filter (round-trip NED)" \
    python scripts/04_consistency_filter.py --config "$CONFIG"

run_step 5 "LLM evaluation (0-shot and 3-shot)" \
    python scripts/05_evaluate_llms.py --config "$CONFIG"

run_step 6 "Causal hallucination detection (CoT)" \
    python scripts/06_hallucination.py --config "$CONFIG"

run_step 7 "Analysis and plots" \
    python scripts/07_analysis.py --config "$CONFIG"

# Step 8 runs only when a human audit CSV exists. It is not part of the
# automatic pipeline: the audit requires a native-speaker annotator.
if [[ -f "${PROJECT}/outputs/audit/human_audit.csv" ]]; then
    run_step 8 "Human audit analysis" \
        python scripts/08_audit_analysis.py --config "$CONFIG"
else
    echo "[SKIP] Step 8: no outputs/audit/human_audit.csv found"
fi

echo ""
echo "=================================================="
echo "Pipeline complete — $(date)"
echo "Results : ${PROJECT}/outputs/"
echo "=================================================="
