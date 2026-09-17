"""
scripts/00_download_offline.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Run this script on a machine WITH internet access BEFORE
transferring the project to the cluster.

It downloads:
  1. XCOPA dataset (English source + Swahili gold)      → models/xcopa/
  2. FLORES-200 dataset                                 → models/flores200/
  3. NLLB-200 translation model                         → models/nllb-200-distilled-1.3B/
  4. COMET-22 quality metric model                      → models/wmt22-comet-da/
  5. All LLMs defined in config.yaml                    → models/<model-name>/

Then rsync the whole project (including models/) to your cluster:

    rsync -avz --progress /path/to/africopa/ \
        user@cluster:/path/to/africopa/

On the cluster, set  offline: true  in config.yaml.
All scripts will then load from local paths, no internet needed.

Usage:
    python scripts/00_download_offline.py --config config.yaml
    python scripts/00_download_offline.py --config config.yaml --skip-llms
    python scripts/00_download_offline.py --config config.yaml --only mistral
"""

import argparse
import sys
import os
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger
from utils.data_utils import load_config


# ── Dataset downloads ─────────────────────────────────────────────────────────

def download_xcopa(output_dir: Path) -> None:
    """Download XCOPA (English source via translation-sw + Swahili gold)."""
    from datasets import load_dataset

    output_dir.mkdir(parents=True, exist_ok=True)

    # English source (via translation-sw config — this is how the dataset is structured)
    logger.info("Downloading XCOPA translation-sw (English source)...")
    ds_en = load_dataset("xcopa", "translation-sw")
    ds_en.save_to_disk(str(output_dir / "translation-sw"))
    logger.success(f"  Saved → {output_dir / 'translation-sw'}")

    # Swahili gold reference
    logger.info("Downloading XCOPA sw (Swahili gold)...")
    ds_sw = load_dataset("xcopa", "sw")
    ds_sw.save_to_disk(str(output_dir / "sw"))
    logger.success(f"  Saved → {output_dir / 'sw'}")


def download_flores(output_dir: Path) -> None:
    """Download FLORES-200 (used for MT quality scoring)."""
    from datasets import load_dataset

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading FLORES-200 (all languages, devtest split)...")

    # The 'all' config gives all languages in one shot
    ds = load_dataset("facebook/flores", "all")
    ds.save_to_disk(str(output_dir))
    logger.success(f"  Saved → {output_dir}")


# ── Model downloads ───────────────────────────────────────────────────────────

def download_hf_model(hf_id: str, local_dir: Path, is_seq2seq: bool = False) -> None:
    """
    Download a HuggingFace model (tokenizer + weights) to local_dir.
    Uses snapshot_download for complete, resumable downloads.
    """
    from huggingface_hub import snapshot_download

    local_dir.mkdir(parents=True, exist_ok=True)

    # Check if already downloaded (look for config.json as sentinel)
    if (local_dir / "config.json").exists():
        logger.info(f"  Already downloaded: {hf_id} → {local_dir}")
        return

    logger.info(f"Downloading model: {hf_id} → {local_dir}")
    snapshot_download(
        repo_id=hf_id,
        local_dir=str(local_dir),
        local_dir_use_symlinks=False,   # copy files, not symlinks — essential for cluster transfer
        ignore_patterns=["*.msgpack", "flax_model*", "tf_model*", "rust_model*"],
    )
    logger.success(f"  Saved → {local_dir}")


def download_comet(model_name: str, local_dir: Path) -> None:
    """
    Download COMET model via the unbabel-comet library.
    Falls back to huggingface_hub snapshot if comet is not installed.
    """
    local_dir.mkdir(parents=True, exist_ok=True)

    if (local_dir / "checkpoints").exists() or (local_dir / "config.json").exists():
        logger.info(f"  COMET already downloaded → {local_dir}")
        return

    logger.info(f"Downloading COMET model: {model_name}")
    try:
        from comet import download_model
        model_path = download_model(model_name)
        # Copy from comet cache to our local_dir
        import shutil
        shutil.copytree(model_path, str(local_dir), dirs_exist_ok=True)
        logger.success(f"  Saved → {local_dir}")
    except ImportError:
        logger.warning("unbabel-comet not installed, downloading via HuggingFace hub instead")
        download_hf_model(model_name, local_dir)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Download all models and datasets for offline cluster use."
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--skip-llms", action="store_true",
        help="Skip LLM downloads (useful if you only need translation + quality)"
    )
    parser.add_argument(
        "--only", default=None,
        help="Download only one model key (e.g. --only mistral)"
    )
    parser.add_argument(
        "--skip-datasets", action="store_true",
        help="Skip dataset downloads (XCOPA, FLORES)"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    offline_dirs = cfg["offline_model_dirs"]
    base = Path(".")   # project root; all paths are relative

    # ── Datasets ─────────────────────────────────────────────────────────────
    if not args.skip_datasets:
        logger.info("\n" + "="*60)
        logger.info("DATASETS")
        logger.info("="*60)

        xcopa_dir = base / offline_dirs["xcopa"]
        download_xcopa(xcopa_dir)

        flores_dir = base / offline_dirs["flores"]
        download_flores(flores_dir)
    else:
        logger.info("Skipping dataset downloads (--skip-datasets)")

    # ── NLLB Translation model ────────────────────────────────────────────────
    logger.info("\n" + "="*60)
    logger.info("TRANSLATION MODEL (NLLB-200)")
    logger.info("="*60)

    nllb_hf_id = cfg["translation"]["model"]
    nllb_dir = base / offline_dirs["nllb"]
    download_hf_model(nllb_hf_id, nllb_dir)

    # ── COMET quality model ───────────────────────────────────────────────────
    logger.info("\n" + "="*60)
    logger.info("MT QUALITY MODEL (COMET-22)")
    logger.info("="*60)

    comet_dir = base / offline_dirs["comet"]
    download_comet(cfg["quality"]["comet_model"], comet_dir)

    # ── LLMs ─────────────────────────────────────────────────────────────────
    if args.skip_llms:
        logger.info("\nSkipping LLM downloads (--skip-llms)")
    else:
        logger.info("\n" + "="*60)
        logger.info("LLMs")
        logger.info("="*60)

        models_cfg = cfg["models"]
        if args.only:
            if args.only not in models_cfg:
                logger.error(f"Unknown model key: '{args.only}'. Options: {list(models_cfg.keys())}")
                sys.exit(1)
            models_cfg = {args.only: models_cfg[args.only]}

        for model_key, model_cfg in models_cfg.items():
            hf_id = model_cfg["hf_id"]
            # Derive local dir key: map model_key to offline_model_dirs key
            dir_key = model_key  # keys match in config
            if dir_key not in offline_dirs:
                logger.warning(f"  No offline dir configured for '{dir_key}', skipping")
                continue
            local_dir = base / offline_dirs[dir_key]
            is_seq2seq = model_cfg.get("chat_template") == "seq2seq"
            download_hf_model(hf_id, local_dir, is_seq2seq=is_seq2seq)

    # ── Summary ───────────────────────────────────────────────────────────────
    logger.info("\n" + "="*60)
    logger.info("DOWNLOAD COMPLETE — Summary")
    logger.info("="*60)

    total_size = 0
    for dirpath in [base / v for v in offline_dirs.values()]:
        if dirpath.exists():
            size = sum(f.stat().st_size for f in dirpath.rglob("*") if f.is_file())
            total_size += size
            logger.info(f"  {str(dirpath):<45} {size/1e9:.1f} GB")

    logger.info(f"\n  Total disk usage: {total_size/1e9:.1f} GB")

    logger.info("""
Next steps:
  1. Set  offline: true  in config.yaml
  2. Transfer project to cluster:
       rsync -avz --progress ./ user@cluster:/path/to/africopa/
  3. On the cluster, run:
       bash run_pipeline.sh --from 1
""")


if __name__ == "__main__":
    main()
