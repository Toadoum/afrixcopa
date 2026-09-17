# Changelog

## v7 (submission release)

Release accompanying the paper submission.

### Added
- **`scripts/08_audit_analysis.py`**: reproduces the paper's central
  negative finding from a human audit CSV. Computes the inversion rate
  with a Wilson score 95% CI, a one-sided exact binomial test against a
  configurable null rate, and a Mann-Whitney U test of NED between
  preserved and inverted items. Writes `outputs/results/audit_summary.csv`
  and a strip plot. Writes a blank CSV template when no audit file exists.
- **Step 8 hook** in `cluster/africopa_full.slurm`, guarded so it runs
  only when `outputs/audit/human_audit.csv` is present. The audit needs a
  native-speaker annotator and is not part of the automatic pipeline.

### Changed
- **`config_cluster.yaml`** and all SLURM scripts: hardcoded absolute paths
  replaced with `${AFRICOPA_ROOT}`. Removes site- and user-specific paths
  from the repository and lets one config work on any machine.
- **`utils/data_utils.py`**: `load_config` now expands `${VAR}` and `~` in
  string values recursively, and warns when a path variable is unset.
- **`README.md`**: rewritten around the paper's framing. Documents the
  audit CSV schema, explains the choice of Wilson over Wald and of exact
  over chi-square, and lists the known limitations from the paper.

## v6_final (current — cluster-validated)

Production-ready release with all fixes from the the cluster production run.

### Fixed
- **`scripts/03_mt_quality.py`**: FLORES loader rewritten to read
  `devtest/devtest.{lang_code}` files directly (the floresp-v2.0-rc.3
  release uses raw text files, not a HuggingFace `DatasetDict`).
  COMET loader now uses local `.ckpt` files when available, falls back
  gracefully when `unbabel-comet` deps cannot be installed offline.
- **`scripts/05_evaluate_llms.py`**:
  - Fixed `NameError: cfg is not defined` in `load_causal_model` /
    `load_seq2seq_model` — `hf_id` now passed as argument and `cfg`
    threaded through `load_model`.
  - `get_bnb_config` now returns `None` if `bitsandbytes` import fails,
    instead of crashing (allows FP16 fallback).
  - Added `parse_answer_seq2seq` for mT0-XL, which generates answer
    text directly rather than `"1"`/`"2"`. Uses normalised edit
    distance against choice1/choice2 with `ΔNED > 0.10` commit
    threshold; abstains otherwise.
- **`scripts/06_hallucination.py`**:
  - Imports rebuilt (the broken `from scripts.evaluate_llms import`
    is replaced with inline definitions of `load_model`,
    `generate_causal`, `generate_seq2seq`, mirroring script 05).
  - `load_model` call now receives `cfg`.
- **`utils/eval_utils.py`**: Added `apply_chat_template(prompt,
  template_type, tokenizer)` (script 06 imports it).
- **`cluster/africopa_full.slurm`**: Added explicit error propagation
  in `run_step` (`set -e` doesn't reach through functions reliably).
  Now exits on first failed step instead of silently continuing.

### Changed
- **`config_cluster.yaml`**: AfroLLaMA replaced with Aya-Expanse-8B
  (`CohereForAI/aya-expanse-8b`), since the original AfroLLaMA repo
  is gated on HuggingFace. The model is keyed as `afrollama` for
  backward compatibility.
- **`README.md`**: Full rewrite with quick-start, output structure,
  offline cluster setup instructions, and known limitations.

### Added
- **`requirements-offline.txt`**: Cluster-installable wheel list,
  separated from `requirements.txt`. Includes notes about COMET
  optional install.
- **`CHANGELOG.md`** (this file).

## v6 (previous)

Initial offline-cluster-ready version. Several integration bugs
fixed in v6_final.
