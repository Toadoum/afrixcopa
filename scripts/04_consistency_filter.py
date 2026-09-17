"""
scripts/04_consistency_filter.py
Round-trip consistency filter: translate each item back to English,
compare against the original using normalized edit distance.
Items where the back-translation is too far from the original are flagged and removed.

This is a purely automatic quality gate — no human judgment required.

Usage:
    python scripts/04_consistency_filter.py --config config.yaml [--dry-run]
"""

import argparse
import sys
import torch
from pathlib import Path

import pandas as pd
from tqdm import tqdm
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent))

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from utils.model_utils import set_offline_env, get_model_path, resolve_llm_path
from utils.nllb_utils import get_forced_bos_id
from utils.data_utils import load_config, load_jsonl, save_jsonl, batch_iter
from utils.eval_utils import normalized_edit_distance


def back_translate_field(
    texts: list[str],
    tokenizer,
    model,
    src_lang: str,
    tgt_lang: str,
    device: str,
    batch_size: int,
    max_length: int,
    num_beams: int,
) -> list[str]:
    """Translate texts from a source language back to English."""
    tokenizer.src_lang = src_lang
    forced_bos_token_id = get_forced_bos_id(tokenizer, tgt_lang)
    results = []

    for batch in tqdm(
        batch_iter(texts, batch_size),
        total=(len(texts) + batch_size - 1) // batch_size,
        leave=False,
    ):
        inputs = tokenizer(
            batch, return_tensors="pt", padding=True,
            truncation=True, max_length=max_length,
        ).to(device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                forced_bos_token_id=forced_bos_token_id,
                num_beams=num_beams,
                max_length=max_length,
            )
        results.extend(tokenizer.batch_decode(outputs, skip_special_tokens=True))
    return results


def filter_language(
    lang_key: str,
    lang_cfg: dict,
    items: list[dict],
    tokenizer,
    model,
    cfg: dict,
) -> tuple[list[dict], pd.DataFrame]:
    """
    Apply round-trip consistency filter to translated items.

    Returns:
        kept_items  : items that pass the filter
        stats_df    : per-item edit distance stats
    """
    device = cfg["translation"]["device"]
    src_lang = lang_cfg["nllb_code"]
    tgt_lang = cfg["translation"]["src_lang"]   # back to English
    threshold = cfg["filter"]["edit_distance_threshold"]
    batch_size = cfg["translation"]["batch_size"]
    max_length = cfg["translation"]["max_length"]
    num_beams = cfg["translation"]["num_beams"]

    logger.info(f"\nFiltering: {lang_cfg['name']} ({len(items)} items)")

    # Back-translate premise (most information-dense field)
    premises_translated = [item["premise"] for item in items]
    logger.info("  Back-translating premises...")
    premises_back = back_translate_field(
        premises_translated, tokenizer, model,
        src_lang, tgt_lang, device,
        batch_size, max_length, num_beams,
    )

    # Compute normalized edit distance against English original
    records = []
    kept_items = []

    for item, back in zip(items, premises_back):
        original_en = item["premise_en"].lower().strip()
        back_en = back.lower().strip()
        dist = normalized_edit_distance(original_en, back_en)
        passed = dist <= threshold

        records.append({
            "idx": item["idx"],
            "original_premise": original_en,
            "back_translated": back_en,
            "edit_distance": round(dist, 4),
            "passed": passed,
        })

        if passed:
            item["rt_edit_distance"] = round(dist, 4)
            kept_items.append(item)

    stats_df = pd.DataFrame(records)
    n_total = len(items)
    n_kept = len(kept_items)
    n_dropped = n_total - n_kept

    logger.info(
        f"  Threshold: {threshold} | "
        f"Kept: {n_kept}/{n_total} ({100*n_kept/n_total:.1f}%) | "
        f"Dropped: {n_dropped} ({100*n_dropped/n_total:.1f}%)\n"
        f"  Mean edit distance: {stats_df['edit_distance'].mean():.3f} "
        f"(std: {stats_df['edit_distance'].std():.3f})"
    )

    return kept_items, stats_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Show filter stats without writing files")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_offline_env(cfg)
    translations_dir = Path(cfg["paths"]["translations_dir"])
    scores_dir = Path(cfg["paths"]["scores_dir"])
    scores_dir.mkdir(parents=True, exist_ok=True)

    min_items = cfg["filter"]["min_items_per_language"]
    model_name = get_model_path(cfg, "nllb")
    device = cfg["translation"]["device"]

    # Load back-translation model
    logger.info(f"Loading NLLB model for back-translation: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map=device,
    )
    model.eval()

    summary = []

    for lang_key, lang_cfg in cfg["languages"].items():
        trans_path = translations_dir / f"xcopa_{lang_key}.jsonl"
        if not trans_path.exists():
            logger.warning(f"  [{lang_cfg['name']}] Translation file not found, skipping: {trans_path}")
            continue

        items = load_jsonl(trans_path)
        kept_items, stats_df = filter_language(
            lang_key, lang_cfg, items, tokenizer, model, cfg
        )

        # Save filter stats
        stats_path = scores_dir / f"filter_stats_{lang_key}.csv"
        if not args.dry_run:
            stats_df.to_csv(stats_path, index=False)

        # Write filtered dataset
        filtered_path = translations_dir / f"xcopa_{lang_key}_filtered.jsonl"
        if len(kept_items) < min_items:
            logger.warning(
                f"  [{lang_cfg['name']}] Only {len(kept_items)} items survive filter "
                f"(minimum: {min_items}). Language will be flagged as low-quality."
            )

        if not args.dry_run:
            save_jsonl(kept_items, filtered_path)

        summary.append({
            "language": lang_cfg["name"],
            "total": len(items),
            "kept": len(kept_items),
            "dropped": len(items) - len(kept_items),
            "retention_pct": round(100 * len(kept_items) / len(items), 1),
            "mean_edit_dist": round(stats_df["edit_distance"].mean(), 3),
            "flagged_low_quality": len(kept_items) < min_items,
        })

    # Print summary table
    summary_df = pd.DataFrame(summary)
    logger.info(f"\nFilter summary:\n{summary_df.to_string(index=False)}")

    if not args.dry_run:
        summary_path = scores_dir / "filter_summary.csv"
        summary_df.to_csv(summary_path, index=False)
        logger.success(f"\nFiltering complete. Filtered datasets in: {translations_dir}")
    else:
        logger.info("\n[DRY RUN] No files written.")


if __name__ == "__main__":
    main()
