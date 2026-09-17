#!/usr/bin/env bash
# =============================================================================
# run_local.sh — Run on your LOCAL machine (with internet)
#
# Does ONLY two things:
#   1. Download XCOPA dataset (English source + Swahili gold) → data/
#   2. Download all models (NLLB, COMET, FLORES, 5 LLMs)    → models/
#
# Everything else (translation, evaluation, analysis) runs on the cluster.
#
# Usage:
#   bash run_local.sh                    # download data + all models
#   bash run_local.sh --skip-llms        # data + NLLB/COMET only (faster test)
#   bash run_local.sh --only mistral     # download one LLM only
# =============================================================================

set -euo pipefail

SKIP_LLMS=""
ONLY_MODEL=""

while [[ $# -gt 0 ]]; do
  case $1 in
    --skip-llms)   SKIP_LLMS="--skip-llms";   shift ;;
    --only)        ONLY_MODEL="--only $2";     shift 2 ;;
    --help)
      sed -n '2,15p' "$0" | sed 's/^# //'
      exit 0 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

log()     { echo -e "\n\033[1;34m[AfriCOPA-local] $1\033[0m"; }
ok()      { echo -e "\033[1;32m✓ $1\033[0m"; }
warn()    { echo -e "\033[1;33m⚠ $1\033[0m"; }

log "Step 1: Prepare XCOPA dataset (data/)"
python scripts/01_download_xcopa.py --config config.yaml
ok "XCOPA data ready"

log "Step 2: Download models (models/)"
warn "This will download ~60-80 GB — make sure you have enough disk space."
warn "Use --skip-llms to download only NLLB + COMET first (~10 GB)."
python scripts/00_download_offline.py --config config.yaml $SKIP_LLMS $ONLY_MODEL
ok "Models downloaded"

log "All local steps complete."
echo ""
echo "Next: transfer to the cluster and submit jobs:"
echo ""
echo "  rsync -avz --progress ./ user@cluster:${AFRICOPA_ROOT}/"
echo ""
echo "  # On the cluster:"
echo "  cp config_cluster.yaml config.yaml"
echo "  bash cluster/setup_env.sh"
echo "  bash cluster/submit.sh"
