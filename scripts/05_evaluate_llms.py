"""
scripts/05_evaluate_llms.py
Evaluate open-source LLMs on AfriXCOPA in zero-shot and 3-shot settings.

Changes vs. initial version:
  1. 3-shot examples are loaded in the TARGET language (translated by script 02),
     not in English — so prompts are fully in the target language throughout.
  2. Per-item rt_edit_distance (from script 04 filter) is carried into prediction
     records, enabling the item-level regression in script 07.
  3. Swahili gold comparison: for Swahili only, runs evaluation on both the
     NLLB-translated items AND the XCOPA human-translated gold, computing the
     accuracy delta as a direct measure of MT-induced causal incoherence.

Usage:
    python scripts/05_evaluate_llms.py --config config.yaml
    python scripts/05_evaluate_llms.py --config config.yaml --model mistral --lang hausa --shots 0
"""

import argparse
import sys
import json
import torch
from pathlib import Path

import pandas as pd
from tqdm import tqdm
from loguru import logger
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    BitsAndBytesConfig,
)

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.model_utils import set_offline_env, get_model_path, resolve_llm_path
from utils.data_utils import load_config, load_jsonl, save_jsonl, batch_iter
from utils.eval_utils import (
    build_prompt, parse_answer, compute_accuracy,
    FEW_SHOT_EXAMPLE_EN, DIRECT_TEMPLATE,
)


# ── Model loading ─────────────────────────────────────────────────────────────

def get_bnb_config():
    """
    Returns a BitsAndBytesConfig for 4-bit NF4 quantization.
    Falls back to None if bitsandbytes is not available.
    """
    try:
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    except Exception as e:
        logger.warning(f"bitsandbytes not available ({e}), loading in fp16/bf16 instead")
        return None


def load_causal_model(model_cfg: dict, device: str, hf_id: str):
    """Load a causal LM (decoder-only) with optional 4-bit quantization."""
    logger.info(f"Loading causal model: {hf_id}")

    bnb_config = get_bnb_config() if model_cfg.get("load_in_4bit", False) else None
    dtype = getattr(torch, model_cfg.get("dtype", "bfloat16"))

    tokenizer = AutoTokenizer.from_pretrained(hf_id, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        hf_id,
        quantization_config=bnb_config,
        torch_dtype=dtype if not bnb_config else None,
        device_map="auto" if device == "cuda" else device,
        trust_remote_code=True,
    )
    model.eval()
    return tokenizer, model


def load_seq2seq_model(model_cfg: dict, device: str, hf_id: str):
    """Load a seq2seq model (encoder-decoder), e.g. mT0."""
    logger.info(f"Loading seq2seq model: {hf_id}")

    dtype = getattr(torch, model_cfg.get("dtype", "float16"))
    tokenizer = AutoTokenizer.from_pretrained(hf_id)

    model = AutoModelForSeq2SeqLM.from_pretrained(
        hf_id,
        torch_dtype=dtype,
        device_map="auto" if device == "cuda" else device,
        trust_remote_code=True,
    )
    model.eval()
    return tokenizer, model


def load_model(model_key: str, model_cfg: dict, device: str, cfg: dict):
    """Dispatch to the right loading function based on chat_template type."""
    hf_id = resolve_llm_path(cfg, model_key)
    if model_cfg["chat_template"] == "seq2seq":
        return load_seq2seq_model(model_cfg, device, hf_id), "seq2seq"
    else:
        return load_causal_model(model_cfg, device, hf_id), "causal"


# ── Inference ─────────────────────────────────────────────────────────────────

def apply_chat_template(prompt: str, template_type: str, tokenizer) -> str:
    """Apply the appropriate chat template to the raw prompt string."""
    if template_type in ("mistral", "llama"):
        messages = [{"role": "user", "content": prompt}]
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            return prompt  # fallback: raw prompt

    elif template_type == "aya":
        messages = [{"role": "user", "content": prompt}]
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            return prompt

    else:  # completion / seq2seq — use raw prompt
        return prompt


def generate_causal(
    prompts: list[str],
    tokenizer,
    model,
    max_new_tokens: int,
    device: str,
) -> list[str]:
    inputs = tokenizer(
        prompts, return_tensors="pt",
        padding=True, truncation=True, max_length=1024
    ).to(device if device != "auto" else next(model.parameters()).device)

    input_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    # Decode only the newly generated tokens
    return tokenizer.batch_decode(
        outputs[:, input_len:], skip_special_tokens=True
    )


def generate_seq2seq(
    prompts: list[str],
    tokenizer,
    model,
    max_new_tokens: int,
    device: str,
) -> list[str]:
    inputs = tokenizer(
        prompts, return_tensors="pt",
        padding=True, truncation=True, max_length=512
    ).to(device if device != "auto" else next(model.parameters()).device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    return tokenizer.batch_decode(outputs, skip_special_tokens=True)


# ── Seq2seq answer parsing ────────────────────────────────────────────────────

def parse_answer_seq2seq(output: str, choice1: str, choice2: str):
    """
    For seq2seq models (mT0) that generate the answer text directly
    rather than outputting '1' or '2'.
    Matches output against choice1/choice2 by normalized edit distance.

    Returns 0 (choice1) or 1 (choice2) or None if ambiguous.
    Abstains when neither choice is clearly closer (|d1 - d2| < 0.1).
    """
    import editdistance
    output = output.strip().lower()
    c1 = choice1.strip().lower()
    c2 = choice2.strip().lower()

    if not output:
        return None

    # Exact match
    if output == c1:
        return 0
    if output == c2:
        return 1

    # Substring containment
    if output in c1 or c1 in output:
        return 0
    if output in c2 or c2 in output:
        return 1

    # Normalized edit distance comparison
    max_len = max(len(output), 1)
    d1 = editdistance.eval(output, c1) / max(len(c1), max_len)
    d2 = editdistance.eval(output, c2) / max(len(c2), max_len)

    # Commit only when one is clearly closer
    if d1 < d2 - 0.10:
        return 0
    if d2 < d1 - 0.10:
        return 1

    # Otherwise abstain
    return None


# ── Evaluation loop ───────────────────────────────────────────────────────────

def load_few_shot_examples(
    lang_key: str,
    translations_dir: Path,
    n_shots: int,
) -> list[dict] | None:
    """
    Load translated few-shot examples for a language.
    Falls back to English examples if translation file is missing,
    logging a warning so the user knows.
    """
    if n_shots == 0:
        return None

    import json
    from utils.eval_utils import FEW_SHOT_EXAMPLE_EN

    path = translations_dir / f"few_shot_{lang_key}.json"
    if path.exists():
        with open(path) as f:
            examples = json.load(f)
        return examples[:n_shots]

    logger.warning(
        f"  Translated few-shot file not found for '{lang_key}': {path}\n"
        f"  Falling back to English few-shot examples. "
        f"Run script 02 to generate translated examples."
    )
    return FEW_SHOT_EXAMPLE_EN[:n_shots]


def evaluate_model_on_language(
    model_key: str,
    model_cfg: dict,
    tokenizer,
    model,
    model_type: str,
    lang_key: str,
    lang_name: str,
    items: list[dict],
    n_shots: int,
    cfg: dict,
    translations_dir: Path,
    condition: str = "nllb",     # "nllb" | "gold" — for Swahili comparison
) -> list[dict]:
    """
    Run evaluation for one model × language × shot setting.
    Returns list of per-item prediction dicts.

    'condition' distinguishes NLLB translations from XCOPA gold (Swahili only).
    """
    # Load few-shot examples in the target language (not English)
    few_shot_examples  = load_few_shot_examples(lang_key, translations_dir, n_shots)
    template_type      = model_cfg["chat_template"]
    max_new_tokens     = cfg["evaluation"]["max_new_tokens"]
    batch_size         = cfg["evaluation"]["batch_size"]
    device             = cfg["translation"]["device"]

    predictions = []

    for batch in tqdm(
        batch_iter(items, batch_size),
        total=(len(items) + batch_size - 1) // batch_size,
        desc=f"  {model_key} | {lang_name} | {n_shots}-shot | {condition}",
        leave=False,
    ):
        raw_prompts = [
            build_prompt(item, mode="direct", few_shot_examples=few_shot_examples)
            for item in batch
        ]
        prompts = [apply_chat_template(p, template_type, tokenizer) for p in raw_prompts]

        if model_type == "seq2seq":
            outputs = generate_seq2seq(prompts, tokenizer, model, max_new_tokens, device)
        else:
            outputs = generate_causal(prompts, tokenizer, model, max_new_tokens, device)

        for item, output in zip(batch, outputs):
            if model_type == "seq2seq":
                pred = parse_answer_seq2seq(output, item["choice1"], item["choice2"])
            else:
                pred = parse_answer(output)
            predictions.append({
                "idx":              item["idx"],
                "language":         lang_key,
                "language_name":    lang_name,
                "model":            model_key,
                "n_shots":          n_shots,
                "condition":        condition,
                "question_type":    item["question"],
                "label":            item["label"],
                "prediction":       pred,
                "correct":          (pred == item["label"]) if pred is not None else False,
                "abstained":        pred is None,
                "raw_output":       output,
                "premise":          item["premise"],
                "choice1":          item["choice1"],
                "choice2":          item["choice2"],
                # Per-item MT coherence score for item-level regression (script 07)
                "rt_edit_distance": item.get("rt_edit_distance"),
            })

    return predictions


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--model", default=None, help="Single model key to evaluate")
    parser.add_argument("--lang", default=None, help="Single language key to evaluate")
    parser.add_argument("--shots", type=int, default=None, help="0 or 3")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_offline_env(cfg)
    translations_dir = Path(cfg["paths"]["translations_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    models_cfg = cfg["models"]
    languages_cfg = cfg["languages"]
    shot_settings = cfg["evaluation"]["shots"]
    device = cfg["translation"]["device"]

    # Filtering by CLI args
    if args.model:
        models_cfg = {args.model: models_cfg[args.model]}
    if args.lang:
        languages_cfg = {args.lang: languages_cfg[args.lang]}
    if args.shots is not None:
        shot_settings = [args.shots]

    all_predictions = []
    all_accuracy_rows = []

    for model_key, model_cfg in models_cfg.items():
        logger.info(f"\n{'='*60}\nModel: {model_key} ({model_cfg['hf_id']})\n{'='*60}")

        # Load model
        (tokenizer, model), model_type = load_model(model_key, model_cfg, device, cfg)

        for lang_key, lang_cfg in languages_cfg.items():
            filtered_path = translations_dir / f"xcopa_{lang_key}_filtered.jsonl"
            if not filtered_path.exists():
                logger.warning(f"  Filtered file not found: {filtered_path}, skipping")
                continue

            items = load_jsonl(filtered_path)
            lang_name = lang_cfg["name"]

            for n_shots in shot_settings:
                # Check if already done
                out_path = results_dir / f"preds_{model_key}_{lang_key}_{n_shots}shot.jsonl"
                if out_path.exists():
                    logger.info(f"  [{model_key}|{lang_name}|{n_shots}-shot] Already exists, loading")
                    preds = load_jsonl(out_path)
                else:
                    preds = evaluate_model_on_language(
                        model_key, model_cfg, tokenizer, model, model_type,
                        lang_key, lang_name, items, n_shots, cfg,
                        translations_dir=translations_dir,
                        condition="nllb",
                    )
                    save_jsonl(preds, out_path)

                # ── Swahili gold comparison (Part I of paper) ─────────────────
                # Run a parallel evaluation on the XCOPA human-translated Swahili
                # gold to directly measure the accuracy cost of MT-induced
                # causal incoherence.
                if lang_key == "swahili" and n_shots == 0:
                    gold_path = Path(cfg["paths"]["data_dir"]) / "xcopa_sw_gold.jsonl"
                    gold_out  = results_dir / f"preds_{model_key}_swahili_gold_0shot.jsonl"
                    if gold_path.exists() and not gold_out.exists():
                        gold_items = load_jsonl(gold_path)
                        logger.info(f"  [{model_key}|Swahili] Running on XCOPA gold reference...")
                        gold_preds = evaluate_model_on_language(
                            model_key, model_cfg, tokenizer, model, model_type,
                            "swahili", "Swahili", gold_items, 0, cfg,
                            translations_dir=translations_dir,
                            condition="gold",
                        )
                        save_jsonl(gold_preds, gold_out)

                        # Log the NLLB vs. gold delta immediately
                        nllb_acc = compute_accuracy(
                            [p["prediction"] for p in preds],
                            [p["label"] for p in preds]
                        )["accuracy"]
                        gold_acc = compute_accuracy(
                            [p["prediction"] for p in gold_preds],
                            [p["label"] for p in gold_preds]
                        )["accuracy"]
                        logger.info(
                            f"  [{model_key}|Swahili] "
                            f"NLLB acc={nllb_acc:.3f} | Gold acc={gold_acc:.3f} | "
                            f"Delta={gold_acc - nllb_acc:+.3f} (MT causal incoherence cost)"
                        )

                # Compute accuracy
                labels = [p["label"] for p in preds]
                predictions_parsed = [p["prediction"] for p in preds]
                acc = compute_accuracy(predictions_parsed, labels)

                # Per question type
                cause_preds = [p for p in preds if p["question_type"] == "cause"]
                effect_preds = [p for p in preds if p["question_type"] == "effect"]

                acc_cause = compute_accuracy(
                    [p["prediction"] for p in cause_preds],
                    [p["label"] for p in cause_preds]
                )
                acc_effect = compute_accuracy(
                    [p["prediction"] for p in effect_preds],
                    [p["label"] for p in effect_preds]
                )

                row = {
                    "model": model_key,
                    "language": lang_key,
                    "language_name": lang_name,
                    "n_shots": n_shots,
                    **{f"overall_{k}": v for k, v in acc.items()},
                    **{f"cause_{k}": v for k, v in acc_cause.items()},
                    **{f"effect_{k}": v for k, v in acc_effect.items()},
                }
                all_accuracy_rows.append(row)
                all_predictions.extend(preds)

                logger.info(
                    f"  [{model_key}|{lang_name}|{n_shots}-shot] "
                    f"Acc={acc['accuracy']:.3f} | "
                    f"Cause={acc_cause['accuracy']:.3f} | "
                    f"Effect={acc_effect['accuracy']:.3f} | "
                    f"Abstain={acc['abstention_rate']:.3f}"
                )

        # Unload model to free VRAM before loading next
        del model, tokenizer
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        logger.info(f"  [{model_key}] Unloaded from memory")

    # Save accuracy summary
    acc_df = pd.DataFrame(all_accuracy_rows)
    acc_path = results_dir / "accuracy_summary.csv"
    acc_df.to_csv(acc_path, index=False)

    logger.info(f"\nAccuracy summary:\n{acc_df[['model','language_name','n_shots','overall_accuracy']].to_string(index=False)}")
    logger.success(f"\nEvaluation complete. Results in: {results_dir}")


if __name__ == "__main__":
    main()
