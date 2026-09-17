"""
scripts/01_download_xcopa.py
Download XCOPA English source (and Swahili gold reference) from HuggingFace,
or load from disk in offline mode.

NOTE on XCOPA HuggingFace structure:
  The dataset has no standalone 'en' config. English source text lives inside
  every 'translation-*' config (all identical). We use 'translation-sw' as
  the source since Swahili is one of our target languages and it lets us
  keep both configs in a single download.

Usage:
    python scripts/01_download_xcopa.py --config config.yaml
    python scripts/01_download_xcopa.py --config config.yaml --verify
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger
from utils.data_utils import load_config, save_jsonl, xcopa_item_to_dict
from utils.model_utils import set_offline_env, get_dataset


def download_xcopa_english(cfg: dict, output_path: Path) -> list[dict]:
    """
    Load XCOPA English source.
    Uses 'translation-sw' config — the English premise/choices are identical
    across all translation-* configs; we pick sw since it's our gold language.
    """
    logger.info("Loading XCOPA English source (via translation-sw config)...")
    test_split = get_dataset(cfg, "xcopa", subset="translation-sw", split="test")
    logger.info(f"  → {len(test_split)} items")

    items = [xcopa_item_to_dict(dict(row)) for row in test_split]
    save_jsonl(items, output_path)
    return items


def download_xcopa_swahili(cfg: dict, output_path: Path) -> list[dict]:
    """
    Load XCOPA Swahili gold translations.
    Used in Part I of the paper: direct comparison of NLLB translations
    against professional human translations to quantify MT causal incoherence cost.
    """
    logger.info("Loading XCOPA Swahili gold reference (sw config)...")
    test_split = get_dataset(cfg, "xcopa", subset="sw", split="test")
    logger.info(f"  → {len(test_split)} items")

    items = [xcopa_item_to_dict(dict(row)) for row in test_split]
    save_jsonl(items, output_path)
    return items


def verify_english_consistency(cfg: dict) -> bool:
    """
    Sanity check: verify English text in translation-sw and translation-ta configs
    is identical (it should be — same English source for all XCOPA translations).
    """
    logger.info("Verifying English consistency across translation configs...")
    en_sw = get_dataset(cfg, "xcopa", subset="translation-sw", split="test")
    en_ta = get_dataset(cfg, "xcopa", subset="translation-ta", split="test")

    mismatches = 0
    for i in range(min(50, len(en_sw))):
        if en_sw[i]["premise"] != en_ta[i]["premise"]:
            logger.warning(f"  Item {i}: premise mismatch!")
            mismatches += 1

    if mismatches == 0:
        logger.success("  English text is consistent across translation configs")
        return True
    else:
        logger.warning(f"  {mismatches} mismatches found — check dataset version")
        return False


def print_sample(items: list[dict], n: int = 3) -> None:
    logger.info("\nSample items:")
    for item in items[:n]:
        logger.info(
            f"  [{item['idx']}] Q={item['question']} | label={item['label']}\n"
            f"    Premise : {item['premise']}\n"
            f"    Choice 1: {item['choice1']}\n"
            f"    Choice 2: {item['choice2']}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--verify", action="store_true",
        help="Verify English consistency across translation configs"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_offline_env(cfg)   # sets HF_*_OFFLINE env vars if offline: true

    data_dir = Path(cfg["paths"]["data_dir"])
    data_dir.mkdir(parents=True, exist_ok=True)

    if args.verify:
        verify_english_consistency(cfg)

    en_path = data_dir / "xcopa_en.jsonl"
    en_items = download_xcopa_english(cfg, en_path)
    print_sample(en_items)

    sw_path = data_dir / "xcopa_sw_gold.jsonl"
    download_xcopa_swahili(cfg, sw_path)

    cause_n  = sum(1 for i in en_items if i["question"] == "cause")
    effect_n = sum(1 for i in en_items if i["question"] == "effect")
    logger.info(
        f"\nDataset stats:"
        f"\n  Total         : {len(en_items)}"
        f"\n  Cause-finding : {cause_n} ({100*cause_n/len(en_items):.1f}%)"
        f"\n  Effect-finding: {effect_n} ({100*effect_n/len(en_items):.1f}%)"
        f"\n  Label=0 (choice1 correct): {sum(1 for i in en_items if i['label'] == 0)}"
        f"\n  Label=1 (choice2 correct): {sum(1 for i in en_items if i['label'] == 1)}"
    )
    logger.success(f"\nFiles written:\n  {en_path}\n  {sw_path}")


if __name__ == "__main__":
    main()
