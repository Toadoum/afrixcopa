#!/bin/bash
# ============================================================
# cluster/submit.sh
# Submit the full AfriCOPA pipeline as a chain of SLURM jobs.
# Each job starts only after its dependency succeeds.
#
# Usage:
#   cd ${AFRICOPA_ROOT}
#   bash cluster/submit.sh              # submit all steps
#   bash cluster/submit.sh --from 5     # resubmit from step 5
#   bash cluster/submit.sh --dry-run    # print commands, don't submit
#
# Job chain:
#   01_data → 02_translate → 03_04_quality →
#   05_eval (mistral, aya_8b, mt0_xl, afrollama, xglm — parallel) →
#   06_hallucination → 07_analysis
# ============================================================

set -euo pipefail

PROJECT="${AFRICOPA_ROOT}"
CLUSTER_DIR="$PROJECT/cluster"
LOG_DIR="$PROJECT/logs"
FROM_STEP=1
DRY_RUN=false

# ── Argument parsing ──────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case $1 in
        --from)    FROM_STEP="$2"; shift 2 ;;
        --dry-run) DRY_RUN=true; shift ;;
        --help)
            echo "Usage: bash cluster/submit.sh [--from N] [--dry-run]"
            echo "  --from N    : start submission from step N (1-7)"
            echo "  --dry-run   : show sbatch commands without submitting"
            exit 0 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

mkdir -p "$LOG_DIR"

# ── Submit helper ─────────────────────────────────────────────
submit() {
    local script="$1"
    local dep_flag="$2"   # e.g. "--dependency=afterok:12345" or ""
    local name
    name=$(grep "job-name" "$script" | head -1 | sed 's/.*job-name=//')

    local cmd="sbatch $dep_flag $script"

    if $DRY_RUN; then
        echo "[DRY RUN] $cmd"
        echo "999999"   # fake job ID
        return
    fi

    local output
    output=$(sbatch $dep_flag "$script" 2>&1)
    local job_id
    job_id=$(echo "$output" | grep -oP '(?<=Submitted batch job )\d+')

    if [[ -z "$job_id" ]]; then
        echo "ERROR: sbatch failed for $script"
        echo "$output"
        exit 1
    fi

    echo "  Submitted: $name → job $job_id"
    echo "$job_id"
}

should_run() {
    [[ "$1" -ge "$FROM_STEP" ]]
}

echo "=============================================="
echo "AfriCOPA — SLURM Job Submission"
echo "Cluster  : the cluster"
echo "User dir : $PROJECT"
echo "From step: $FROM_STEP"
$DRY_RUN && echo "Mode     : DRY RUN"
echo "=============================================="

JOB01="" JOB02="" JOB0304="" EVAL_JOBS=() JOB06="" JOB07=""

# ── Step 1: Data prep (CPU) ───────────────────────────────────
if should_run 1; then
    JOB01=$(submit "$CLUSTER_DIR/job_01_data.slurm" "")
fi

# ── Step 2: Translation (H100) ────────────────────────────────
if should_run 2; then
    DEP=""
    [[ -n "$JOB01" ]] && DEP="--dependency=afterok:$JOB01"
    JOB02=$(submit "$CLUSTER_DIR/job_02_translate.slurm" "$DEP")
fi

# ── Steps 3+4: Quality + Filter (H100) ───────────────────────
if should_run 3; then
    DEP=""
    [[ -n "$JOB02" ]] && DEP="--dependency=afterok:$JOB02"
    JOB0304=$(submit "$CLUSTER_DIR/job_03_04_quality.slurm" "$DEP")
fi

# ── Step 5: LLM Evaluation — one job per model (H100, parallel) ─
if should_run 5; then
    DEP=""
    [[ -n "$JOB0304" ]] && DEP="--dependency=afterok:$JOB0304"

    for MODEL_KEY in mistral aya_8b mt0_xl afrollama xglm; do
        # Generate per-model SLURM script from template
        SCRIPT="$LOG_DIR/job_05_eval_${MODEL_KEY}.slurm"
        sed "s/MODEL_KEY/$MODEL_KEY/g" \
            "$CLUSTER_DIR/job_05_eval_template.slurm" > "$SCRIPT"

        JOB_ID=$(submit "$SCRIPT" "$DEP")
        EVAL_JOBS+=("$JOB_ID")
        echo "    [model=$MODEL_KEY, job=$JOB_ID]"
    done
fi

# ── Step 6: Hallucination (H100, after ALL eval jobs) ─────────
if should_run 6; then
    DEP=""
    if [[ ${#EVAL_JOBS[@]} -gt 0 ]]; then
        # Wait for all 5 eval jobs
        DEP="--dependency=afterok:$(IFS=:; echo "${EVAL_JOBS[*]}")"
    fi
    JOB06=$(submit "$CLUSTER_DIR/job_06_hallucination.slurm" "$DEP")
fi

# ── Step 7: Analysis (CPU, after hallucination) ───────────────
if should_run 7; then
    DEP=""
    [[ -n "$JOB06" ]] && DEP="--dependency=afterok:$JOB06"
    JOB07=$(submit "$CLUSTER_DIR/job_07_analysis.slurm" "$DEP")
fi

# ── Summary ───────────────────────────────────────────────────
echo ""
echo "=============================================="
echo "Submitted job chain:"
[[ -n "$JOB01"   ]] && echo "  Step 1 (data)         → job $JOB01"
[[ -n "$JOB02"   ]] && echo "  Step 2 (translate)    → job $JOB02"
[[ -n "$JOB0304" ]] && echo "  Steps 3+4 (quality)   → job $JOB0304"
for i in "${!EVAL_JOBS[@]}"; do
    KEYS=(mistral aya_8b mt0_xl afrollama xglm)
    echo "  Step 5 (${KEYS[$i]})      → job ${EVAL_JOBS[$i]}"
done
[[ -n "$JOB06"   ]] && echo "  Step 6 (hallucination)→ job $JOB06"
[[ -n "$JOB07"   ]] && echo "  Step 7 (analysis)     → job $JOB07"
echo "=============================================="
echo ""
echo "Monitor with:"
echo "  squeue -u \$USER"
echo "  tail -f $LOG_DIR/02_translate_*.out"
echo ""
echo "If a job fails, resubmit from that step:"
echo "  bash cluster/submit.sh --from 5"
