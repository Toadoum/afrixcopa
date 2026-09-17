"""
scripts/03_mt_quality.py
Compute MT quality scores for each translated language:
  - ChrF++ (sacrebleu) using FLORES-200 as reference
  - COMET-22 (Unbabel) using FLORES-200 as reference

FLORES-200 is used as a reference because:
  1. It covers all 6 of our target languages
  2. It was professionally translated (not MT)
  3. It provides a domain-neutral reference for NLLB quality estimation

Strategy:
  - Translate 50 FLORES-200 devtest sentences (English → target language) using NLLB
  - Compare against FLORES-200 gold reference using ChrF++ and COMET
  - These scores become language-level MT quality proxies used in the regression (script 07)

Additionally, for Swahili only:
  - Compare our NLLB translations of XCOPA directly against the XCOPA Swahili gold
  - This gives item-level quality scores for a validation analysis

Usage:
    python scripts/03_mt_quality.py --config config.yaml
"""

import argparse
import sys
import json
from pathlib import Path

import torch
import pandas as pd
from tqdm import tqdm
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent))

from datasets import load_dataset
from sacrebleu.metrics import CHRF
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from utils.model_utils import set_offline_env, get_model_path, resolve_llm_path
from utils.nllb_utils import get_forced_bos_id
from utils.data_utils import load_config, load_jsonl, save_jsonl, batch_iter


FLORES_N_SENTENCES = 50   # number of FLORES sentences to use for quality estimation


def translate_flores(
    flores_en: list[str],
    tokenizer,
    model,
    src_lang: str,
    tgt_lang: str,
    device: str,
    batch_size: int = 8,
    max_length: int = 256,
    num_beams: int = 5,
) -> list[str]:
    """Translate FLORES English sentences into target language."""
    translations = []
    tokenizer.src_lang = src_lang
    forced_bos_token_id = get_forced_bos_id(tokenizer, tgt_lang)

    for batch in tqdm(
        batch_iter(flores_en, batch_size),
        total=(len(flores_en) + batch_size - 1) // batch_size,
        desc=f"  Translating FLORES ({tgt_lang})",
        leave=False,
    ):
        inputs = tokenizer(
            batch, return_tensors="pt", padding=True,
            truncation=True, max_length=max_length
        ).to(device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                forced_bos_token_id=forced_bos_token_id,
                num_beams=num_beams,
                max_length=max_length,
            )
        translations.extend(tokenizer.batch_decode(outputs, skip_special_tokens=True))

    return translations


def compute_chrf(hypotheses: list[str], references: list[str], word_order: int = 2) -> float:
    """Compute corpus-level ChrF++ score."""
    chrf = CHRF(word_order=word_order)
    result = chrf.corpus_score(hypotheses, [references])
    return round(float(result.score), 2)


def compute_comet(
    sources: list[str],
    hypotheses: list[str],
    references: list[str],
    model_path: str,
) -> dict:
    """
    Compute COMET scores using the Unbabel COMET model.
    Returns corpus score and segment-level scores.
    Falls back gracefully if COMET (or its deps entmax/jsonargparse) unavailable.
    """
    try:
        from comet import download_model, load_from_checkpoint

        logger.info(f"  Loading COMET model: {model_path}")
        # In offline mode, model_path may be a local directory containing a .ckpt
        from pathlib import Path as _P
        if _P(model_path).exists():
            ckpt_files = list(_P(model_path).glob("**/*.ckpt"))
            if ckpt_files:
                model_path_local = str(ckpt_files[0])
                logger.info(f"  Using local checkpoint: {model_path_local}")
            else:
                model_path_local = download_model(model_path)
        else:
            model_path_local = download_model(model_path)

        comet_model = load_from_checkpoint(model_path_local)

        data = [
            {"src": s, "mt": h, "ref": r}
            for s, h, r in zip(sources, hypotheses, references)
        ]
        output = comet_model.predict(data, batch_size=8, gpus=1 if torch.cuda.is_available() else 0)
        return {
            "corpus_score": round(float(output["system_score"]), 4),
            "segment_scores": [round(float(s), 4) for s in output["scores"]],
        }
    except ImportError:
        logger.warning("unbabel-comet not installed, skipping COMET. Run: pip install unbabel-comet")
        return {"corpus_score": None, "segment_scores": []}
    except Exception as e:
        logger.warning(f"COMET computation failed: {e}")
        return {"corpus_score": None, "segment_scores": []}


def score_language(
    lang_key: str,
    lang_cfg: dict,
    flores_en: list[str],
    flores_refs: list[str],
    tokenizer,
    model,
    cfg: dict,
) -> dict:
    """Compute ChrF++ and COMET for one language."""
    device = cfg["translation"]["device"]
    src_lang = cfg["translation"]["src_lang"]
    tgt_lang = lang_cfg["nllb_code"]

    logger.info(f"\nScoring: {lang_cfg['name']} ({tgt_lang})")

    # Translate FLORES sentences
    hyps = translate_flores(
        flores_en, tokenizer, model,
        src_lang, tgt_lang, device,
        batch_size=cfg["translation"]["batch_size"],
        max_length=cfg["translation"]["max_length"],
        num_beams=cfg["translation"]["num_beams"],
    )

    # ChrF++
    chrf_score = compute_chrf(hyps, flores_refs)
    logger.info(f"  ChrF++: {chrf_score}")

    # COMET
    comet_result = compute_comet(
        flores_en, hyps, flores_refs,
        model_path=get_model_path(cfg, "comet")
    )
    logger.info(f"  COMET : {comet_result['corpus_score']}")

    return {
        "language": lang_key,
        "language_name": lang_cfg["name"],
        "nllb_code": tgt_lang,
        "chrf": chrf_score,
        "comet": comet_result["corpus_score"],
        "flores_n": len(flores_en),
        "sample_translations": list(zip(flores_en[:3], hyps[:3], flores_refs[:3])),
    }


def swahili_item_level_scores(
    xcopa_nllb_sw: list[dict],
    xcopa_gold_sw: list[dict],
    cfg: dict,
) -> pd.DataFrame:
    """
    For Swahili, compute item-level ChrF against XCOPA gold.
    This gives us a fine-grained view of translation quality variance.
    """
    logger.info("\nComputing item-level ChrF for Swahili (NLLB vs XCOPA gold)...")
    chrf = CHRF(word_order=cfg["quality"]["chrf_order"])

    records = []
    gold_by_idx = {item["idx"]: item for item in xcopa_gold_sw}

    for item in xcopa_nllb_sw:
        idx = item["idx"]
        if idx not in gold_by_idx:
            continue
        gold = gold_by_idx[idx]

        for field in ["premise", "choice1", "choice2"]:
            score = chrf.sentence_score(item[field], [gold[field]])
            records.append({
                "idx": idx,
                "field": field,
                "nllb": item[field],
                "gold": gold[field],
                "chrf": round(float(score.score), 2),
            })

    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_offline_env(cfg)
    translations_dir = Path(cfg["paths"]["translations_dir"])
    scores_dir = Path(cfg["paths"]["scores_dir"])
    scores_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(cfg["paths"]["data_dir"])

    # ── Load FLORES-200 ─────────────────────────────────────────────────────
    # floresp-v2.0-rc.3 release: devtest/devtest.{lang_code}, one sentence per line
    logger.info("Loading FLORES-200 devtest for quality reference...")
    flores_n    = cfg["quality"].get("flores_n_sentences", FLORES_N_SENTENCES)
    flores_base = Path(cfg["offline_model_dirs"]["flores"])
    devtest_dir = flores_base / "devtest"

    def read_flores_file(lang_code):
        """Read a FLORES devtest file for a given language code."""
        f = devtest_dir / f"devtest.{lang_code}"
        if not f.exists():
            short = lang_code.split("_")[0]
            f = devtest_dir / f"devtest.{short}"
        if not f.exists():
            return None
        lines = [l.strip() for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        return lines[:flores_n]

    # English source sentences
    flores_en = read_flores_file("eng_Latn")
    if flores_en is None:
        raise FileNotFoundError(
            f"English FLORES file not found at {devtest_dir / 'devtest.eng_Latn'}"
        )
    logger.info(f"  Loaded {len(flores_en)} English FLORES sentences")

    # ── Load NLLB model once ────────────────────────────────────────────────
    model_name = get_model_path(cfg, "nllb")
    device = cfg["translation"]["device"]
    logger.info(f"Loading NLLB model for FLORES translation: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map=device,
    )
    model.eval()

    # ── Score each language ─────────────────────────────────────────────────
    all_scores = []
    for lang_key, lang_cfg in cfg["languages"].items():
        flores_code = lang_cfg["flores_code"]
        flores_refs = read_flores_file(flores_code)
        if flores_refs is None:
            logger.warning(
                f"  FLORES file for {lang_cfg['name']} ({flores_code}) "
                f"not found — skipping quality score"
            )
            continue

        scores = score_language(
            lang_key, lang_cfg,
            flores_en, flores_refs,
            tokenizer, model, cfg,
        )
        all_scores.append(scores)

    # Save scores table
    scores_df = pd.DataFrame([{k: v for k, v in s.items() if k != "sample_translations"} for s in all_scores])
    scores_path = scores_dir / "language_quality_scores.csv"
    scores_df.to_csv(scores_path, index=False)
    logger.info(f"\nLanguage quality scores:\n{scores_df.to_string(index=False)}")

    # Save full scores (with sample translations) as JSON
    full_path = scores_dir / "language_quality_scores_full.json"
    with open(full_path, "w") as f:
        json.dump(all_scores, f, ensure_ascii=False, indent=2)

    # ── Swahili item-level analysis ─────────────────────────────────────────
    sw_nllb_path = translations_dir / "xcopa_swahili.jsonl"
    sw_gold_path = data_dir / "xcopa_sw_gold.jsonl"

    if sw_nllb_path.exists() and sw_gold_path.exists():
        xcopa_nllb_sw = load_jsonl(sw_nllb_path)
        xcopa_gold_sw = load_jsonl(sw_gold_path)
        sw_df = swahili_item_level_scores(xcopa_nllb_sw, xcopa_gold_sw, cfg)
        sw_path = scores_dir / "swahili_item_level_chrf.csv"
        sw_df.to_csv(sw_path, index=False)
        logger.info(
            f"\nSwahili item-level ChrF stats:\n"
            f"  Mean ChrF (premise) : {sw_df[sw_df.field=='premise']['chrf'].mean():.2f}\n"
            f"  Mean ChrF (choice1) : {sw_df[sw_df.field=='choice1']['chrf'].mean():.2f}\n"
            f"  Mean ChrF (choice2) : {sw_df[sw_df.field=='choice2']['chrf'].mean():.2f}"
        )
    else:
        logger.info("Swahili translation not found, skipping item-level analysis")

    logger.success(f"\nQuality scoring complete. Results in: {scores_dir}")


if __name__ == "__main__":
    main()
