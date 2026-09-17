#!/usr/bin/env bash
# =============================================================================
# run_pipeline.sh — Steps 2–7, runs on the CLUSTER (no internet needed)
#
# Requires:
#   - models/ directory transferred from local machine
#   - data/   directory transferred from local machine
#   - config.yaml set to  offline: true  (use config_cluster.yaml as template)
#   - virtualenv activated: source venv/bin/activate
#
# Usage (directly, without SLURM — for testing a single node):
#   bash run_pipeline.sh              # run all steps
#   bash run_pipeline.sh --from 3     # resume from step 3
#   bash run_pipeline.sh --step 5     # run only step 5
#
# For proper SLURM submission (recommended on the cluster):
#   bash cluster/submit.sh
# =============================================================================

set -euo pipefail

CONFIG="config.yaml"
FROM_STEP=2
ONLY_STEP=""

while [[ $# -gt 0 ]]; do
  case $1 in
    --step)   ONLY_STEP="$2"; shift 2 ;;
    --from)   FROM_STEP="$2"; shift 2 ;;
    --config) CONFIG="$2";    shift 2 ;;
    --help)
      sed -n '2,18p' "$0" | sed 's/^# //'
      exit 0 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

log() { echo -e "\n\033[1;34m[AfriCOPA] $1\033[0m"; }
ok()  { echo -e "\033[1;32m✓ $1\033[0m"; }
err() { echo -e "\033[1;31m✗ $1\033[0m"; exit 1; }

should_run() {
  local step=$1
  [[ -n "$ONLY_STEP" ]] && [[ "$step" == "$ONLY_STEP" ]] && return 0
  [[ -n "$ONLY_STEP" ]] && return 1
  [[ "$step" -ge "$FROM_STEP" ]] && return 0
  return 1
}

# ── Sanity checks ─────────────────────────────────────────────────────────────
python3 -c "
import torch, sys
print(f'PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB')
" || err "PyTorch not found — activate venv first: source venv/bin/activate"

python3 -c "
import yaml, sys
cfg = yaml.safe_load(open('$CONFIG'))
if not cfg.get('offline', False):
    print('WARNING: offline: false in config — on the cluster this should be true')
    print('         Run: cp config_cluster.yaml config.yaml')
"

# ── Step 2: Translate ─────────────────────────────────────────────────────────
if should_run 2; then
  log "Step 2: NLLB-200 translation → 6 African languages"
  python scripts/02_translate_nllb.py --config "$CONFIG" --resume
  ok "Step 2 complete"
fi

# ── Step 3: MT quality ────────────────────────────────────────────────────────
if should_run 3; then
  log "Step 3: MT quality scoring (ChrF++, COMET)"
  python scripts/03_mt_quality.py --config "$CONFIG"
  ok "Step 3 complete"
fi

# ── Step 4: Consistency filter ────────────────────────────────────────────────
if should_run 4; then
  log "Step 4: Round-trip consistency filter"
  python scripts/04_consistency_filter.py --config "$CONFIG"
  ok "Step 4 complete"
fi

# ── Step 5: LLM evaluation ────────────────────────────────────────────────────
if should_run 5; then
  log "Step 5: LLM evaluation (all models, 0-shot + 3-shot)"
  python scripts/05_evaluate_llms.py --config "$CONFIG"
  ok "Step 5 complete"
fi

# ── Step 6: Hallucination detection ──────────────────────────────────────────
if should_run 6; then
  log "Step 6: Causal hallucination detection"
  python scripts/06_hallucination.py --config "$CONFIG"
  ok "Step 6 complete"
fi

# ── Step 7: Analysis + plots ──────────────────────────────────────────────────
if should_run 7; then
  log "Step 7: Statistical analysis and plots"
  export MPLBACKEND=Agg
  python scripts/07_analysis.py --config "$CONFIG"
  ok "Step 7 complete"
fi

log "Pipeline complete."
echo ""
echo "Key outputs:"
echo "  outputs/results/accuracy_summary.csv"
echo "  outputs/results/hallucination_summary.csv"
echo "  outputs/results/main_results_table.tex"
echo "  outputs/plots/*.pdf"
