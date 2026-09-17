"""
scripts/02_translate_nllb.py
Translate XCOPA English source into 6 African languages using NLLB-200.

Each translated item has 3 fields translated:
  - premise, choice1, choice2

Gold labels are inherited directly from English COPA (no translation needed).

Also translates the 3 few-shot examples used in the 3-shot evaluation into
each target language, so that few-shot prompts are fully in the target language
(consistent with the paper's methodology).

Usage:
    python scripts/02_translate_nllb.py --config config.yaml [--lang hausa] [--resume]

    --lang     : translate a single language (default: all)
    --resume   : skip languages that already have output files
"""

import argparse
import sys
import torch
from pathlib import Path
from tqdm import tqdm
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent))

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from utils.model_utils import set_offline_env, get_model_path, resolve_llm_path
from utils.nllb_utils import get_forced_bos_id
from utils.data_utils import load_config, load_jsonl, save_jsonl, batch_iter
from utils.eval_utils import FEW_SHOT_EXAMPLE_EN


def translate_few_shot_examples(
    lang_key: str,
    lang_cfg: dict,
    tokenizer,
    model,
    cfg: dict,
    output_dir: Path,
) -> list[dict]:
    """
    Translate the 3 English few-shot examples into the target language.
    These are used in the 3-shot evaluation so prompts are fully in the
    target language, consistent with the paper's methodology.

    Saves to: outputs/translations/few_shot_{lang_key}.json
    Returns the translated list.
    """
    import json

    out_path = output_dir / f"few_shot_{lang_key}.json"
    if out_path.exists():
        with open(out_path) as f:
            return json.load(f)

    device    = cfg["translation"]["device"]
    src_lang  = cfg["translation"]["src_lang"]
    tgt_lang  = lang_cfg["nllb_code"]
    max_len   = cfg["translation"]["max_length"]
    num_beams = cfg["translation"]["num_beams"]

    translated_examples = []
    for ex in FEW_SHOT_EXAMPLE_EN:
        translated = {}
        for field in ("premise", "choice1", "choice2"):
            texts = [ex[field]]
            tokenizer.src_lang = src_lang
            inputs = tokenizer(
                texts, return_tensors="pt", padding=True,
                truncation=True, max_length=max_len,
            ).to(device)
            forced_bos = get_forced_bos_id(tokenizer, tgt_lang)
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    forced_bos_token_id=forced_bos,
                    num_beams=num_beams,
                    max_length=max_len,
                )
            translated[field] = tokenizer.batch_decode(out, skip_special_tokens=True)[0]
        # Inherit non-text fields unchanged
        translated["question"] = ex["question"]
        translated["label"]    = ex["label"]
        translated_examples.append(translated)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(translated_examples, f, ensure_ascii=False, indent=2)

    logger.info(f"  [{lang_cfg['name']}] Few-shot examples translated → {out_path}")
    return translated_examples


def load_nllb_model(model_name: str, device: str):
    logger.info(f"Loading NLLB model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map=device,
    )
    model.eval()
    logger.info(f"  Model loaded on {device}")
    return tokenizer, model


def translate_batch(
    texts: list[str],
    tokenizer,
    model,
    src_lang: str,
    tgt_lang: str,
    device: str,
    max_length: int = 256,
    num_beams: int = 5,
) -> list[str]:
    """Translate a batch of texts from src_lang to tgt_lang using NLLB-200."""
    tokenizer.src_lang = src_lang
    inputs = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    ).to(device)

    forced_bos_token_id = get_forced_bos_id(tokenizer, tgt_lang)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            forced_bos_token_id=forced_bos_token_id,
            num_beams=num_beams,
            max_length=max_length,
        )

    translations = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    return translations


def translate_field(
    items: list[dict],
    field: str,
    tokenizer,
    model,
    src_lang: str,
    tgt_lang: str,
    device: str,
    batch_size: int,
    max_length: int,
    num_beams: int,
) -> list[str]:
    """Translate a single field (e.g. 'premise') across all items."""
    texts = [item[field] for item in items]
    translations = []

    for batch in tqdm(
        batch_iter(texts, batch_size),
        total=(len(texts) + batch_size - 1) // batch_size,
        desc=f"  Translating '{field}'",
        leave=False,
    ):
        translations.extend(
            translate_batch(
                batch, tokenizer, model, src_lang, tgt_lang,
                device, max_length, num_beams
            )
        )
    return translations


def translate_language(
    lang_key: str,
    lang_cfg: dict,
    items: list[dict],
    tokenizer,
    model,
    cfg: dict,
    output_dir: Path,
    resume: bool,
) -> None:
    """Translate all XCOPA items into one target language and save."""
    output_path = output_dir / f"xcopa_{lang_key}.jsonl"

    if resume and output_path.exists():
        logger.info(f"  [{lang_cfg['name']}] Already exists, skipping (--resume)")
        return

    tgt_lang = lang_cfg["nllb_code"]
    src_lang = cfg["translation"]["src_lang"]
    batch_size = cfg["translation"]["batch_size"]
    max_length = cfg["translation"]["max_length"]
    num_beams = cfg["translation"]["num_beams"]
    device = cfg["translation"]["device"]

    logger.info(f"Translating → {lang_cfg['name']} ({tgt_lang})")

    # Translate all 3 text fields
    premises = translate_field(
        items, "premise", tokenizer, model,
        src_lang, tgt_lang, device, batch_size, max_length, num_beams
    )
    choice1s = translate_field(
        items, "choice1", tokenizer, model,
        src_lang, tgt_lang, device, batch_size, max_length, num_beams
    )
    choice2s = translate_field(
        items, "choice2", tokenizer, model,
        src_lang, tgt_lang, device, batch_size, max_length, num_beams
    )

    # Build translated items (labels are inherited from English)
    translated = []
    for i, item in enumerate(items):
        translated.append({
            "idx": item["idx"],
            "language": lang_key,
            "language_name": lang_cfg["name"],
            "nllb_code": tgt_lang,
            # Translated fields
            "premise": premises[i],
            "choice1": choice1s[i],
            "choice2": choice2s[i],
            # Inherited from English source
            "question": item["question"],
            "label": item["label"],
            "changed": item["changed"],
            # English originals (kept for quality scoring and debugging)
            "premise_en": item["premise"],
            "choice1_en": item["choice1"],
            "choice2_en": item["choice2"],
        })

    save_jsonl(translated, output_path)
    logger.success(f"  [{lang_cfg['name']}] Done: {len(translated)} items → {output_path}")

    # Translate few-shot examples into this language (used in 3-shot eval)
    translate_few_shot_examples(lang_key, lang_cfg, tokenizer, model, cfg, output_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--lang", default=None, help="Translate single language key (e.g. hausa)")
    parser.add_argument("--resume", action="store_true", help="Skip already-translated languages")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_offline_env(cfg)
    data_dir = Path(cfg["paths"]["data_dir"])
    output_dir = Path(cfg["paths"]["translations_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load English source
    en_path = data_dir / "xcopa_en.jsonl"
    if not en_path.exists():
        logger.error(f"English source not found at {en_path}. Run script 01 first.")
        sys.exit(1)

    items = load_jsonl(en_path)
    logger.info(f"Loaded {len(items)} English XCOPA items")

    # Determine which languages to translate
    languages = cfg["languages"]
    if args.lang:
        if args.lang not in languages:
            logger.error(f"Unknown language key '{args.lang}'. Options: {list(languages.keys())}")
            sys.exit(1)
        languages = {args.lang: languages[args.lang]}

    # Load model once, reuse across all languages
    model_name = get_model_path(cfg, "nllb")
    device = cfg["translation"]["device"]
    tokenizer, model = load_nllb_model(model_name, device)

    # Translate each language
    for lang_key, lang_cfg in languages.items():
        translate_language(
            lang_key, lang_cfg, items,
            tokenizer, model, cfg, output_dir,
            resume=args.resume,
        )

    logger.success(f"\nAll translations complete. Files in: {output_dir}")


if __name__ == "__main__":
    main()
