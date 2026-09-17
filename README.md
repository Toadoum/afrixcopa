# AfriCOPA

**A diagnostic probe for causal reasoning in African languages, and a test of whether standard MT quality proxies catch what matters.**

Code and pipeline for the paper *"AfriCOPA: When MT Quality Metrics Lie About Causality. A Diagnostic Probe for African-Language Causal Reasoning"* (under review).

Six African languages: **Hausa, Yorùbá, Wolof, Amharic, Swahili, Igbo**.
Four open LLMs: **Mistral-7B, Aya-Expanse-8B, mT0-XL, XGLM-7.5B**.

## What this repository shows

The headline result is negative and methodological. Surface MT proxies (ChrF++, round-trip normalised edit distance) are widely used to gate the construction of machine-translated reasoning benchmarks. A Yorùbá human audit here finds that 34.5% of items passing the round-trip filter contain causal inversions, and NED scores do not separate inverted items from preserved ones (Mann-Whitney p = 0.69).

AfriCOPA is released as a **diagnostic probe, not a benchmark**. Treat the labels as inherited from English and unvalidated in the target languages.

## Quick start

Local, single GPU (24 GB or more recommended):

```bash
pip install -r requirements.txt
bash run_pipeline.sh          # full pipeline
bash run_local.sh             # reduced local test
```

Cluster (SLURM):

```bash
export AFRICOPA_ROOT=/path/to/africopa   # where models/ and outputs/ live
sbatch cluster/africopa_full.slurm

# resume from a specific step
sbatch --export=ALL,FROM_STEP=5 cluster/africopa_full.slurm
```

`config_cluster.yaml` uses `${AFRICOPA_ROOT}` rather than hardcoded absolute paths, so the same config works on any machine. The loader expands the variable at read time and warns if it is unset. Also edit `cluster/africopa_full.slurm` for your site: partition, GPU count, and the venv activation line.

## Pipeline

| Step | Script | Purpose |
|------|--------|---------|
| 1 | `01_download_xcopa.py` | XCOPA English source and Swahili gold |
| 2 | `02_translate_nllb.py` | NLLB-200 translation into 6 languages |
| 3 | `03_mt_quality.py` | ChrF++ against FLORES-200 (50 sentences/lang) |
| 4 | `04_consistency_filter.py` | Round-trip NED filter on premises (τ = 0.50) |
| 5 | `05_evaluate_llms.py` | 0-shot and 3-shot evaluation, abstention-aware for mT0-XL |
| 6 | `06_hallucination.py` | CoT and re-prompt hallucination typing |
| 7 | `07_analysis.py` | Regression, plots, LaTeX results table |
| 8 | `08_audit_analysis.py` | Human audit statistics (see below) |

Run `scripts/00_download_offline.py` once on a machine with internet to stage models for offline use.

## Reproducing the audit statistics

Step 8 is separate from the automatic pipeline because it needs a native-speaker annotator. It takes a CSV at `outputs/audit/human_audit.csv`:

```csv
item_id,lang,ned,gold_label,annotator_choice
yor_001,yoruba,0.312,0,0
yor_002,yoruba,0.288,1,0
```

`gold_label` and `annotator_choice` are 0 (choice1) or 1 (choice2). An item counts as inverted when they differ. Running the script with no file present writes a blank template.

```bash
python scripts/08_audit_analysis.py --config config.yaml
```

It reports, per language:

- Inversion rate with a **Wilson score 95% CI** (Wilson rather than Wald: at n below roughly 40 the Wald interval undercovers and can fall outside [0,1])
- A **one-sided exact binomial test** against a null inversion rate, 5% by default (exact rather than chi-square because the expected count under the null falls below 5)
- A **Mann-Whitney U test** of NED between preserved and inverted items (non-parametric because NED is bounded in [0,1])
- A strip plot of NED by preservation status

## Output structure

```
outputs/
├── translations/
│   ├── xcopa_<lang>.jsonl                 # raw NLLB translations
│   ├── xcopa_<lang>_filtered.jsonl        # after round-trip filter
│   └── few_shot_<lang>.json
├── scores/
│   ├── language_quality_scores.csv        # ChrF++ per language
│   └── swahili_item_level_chrf.csv
├── audit/
│   └── human_audit.csv                    # you provide this
├── results/
│   ├── preds_<model>_<lang>_<n>shot.jsonl
│   ├── accuracy_summary.csv
│   ├── hallucination_summary.csv
│   ├── audit_summary.csv
│   └── main_results_table.tex
└── plots/                                 # PDF and PNG
```

## Offline cluster setup

```bash
# on a machine with internet
python scripts/00_download_offline.py --config config.yaml
pip download -r requirements-offline.txt --dest /tmp/wheels/
rsync -avz models/ user@cluster:/path/to/africopa/models/
rsync -avz /tmp/wheels/ user@cluster:/path/to/wheels/

# on the cluster
pip install /path/to/wheels/*.whl --no-index --find-links /path/to/wheels/
```

Then set absolute paths in `config_cluster.yaml`.

## Notes on models

**Aya-Expanse-8B** occupies the African-specialist slot in place of AfroLLaMA, which is gated on HuggingFace. The config keys it as `afrollama` for backward compatibility.

**mT0-XL** is encoder-decoder and generates answer text rather than "1" or "2". The evaluator matches output against choice1 and choice2 by normalised edit distance and commits only when the two distances differ by more than 0.10; otherwise it records an abstention. Both overall accuracy (abstentions count as wrong) and non-abstention accuracy are reported.

Decoder-only models run in 4-bit NF4; mT0-XL runs in FP16. Set `load_in_4bit: false` in the config to change this.

## Known limitations

Documented in the paper and reproduced here so nobody is surprised:

- The round-trip filter applies to **premises only**. A causally inverted choice field passes undetected.
- ChrF++ uses 50 FLORES sentences per language: small and out of domain.
- The Yorùbá audit uses 29 items and a single annotator.
- COMET-DA is disabled by default because its dependencies are brittle to install offline. Re-enable it in `03_mt_quality.py`.
- CoT re-prompting uses the same model for both passes, which conflates self-consistency with causal alignment.

## Citation

Citation details will be added once the paper is published.

Licensed CC-BY 4.0.
