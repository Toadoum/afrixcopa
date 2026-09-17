"""
scripts/06_hallucination.py
Causal hallucination detection via chain-of-thought cross-checking.

For each model × language:
  1. Re-run inference in CoT mode (ask model to reason before answering)
  2. Extract the reasoning portion from the output
  3. Re-prompt the model with ONLY the reasoning, asking for a final answer
  4. Flag items where the two answers disagree → causal hallucination

This is fully automatic: no human judgment needed at any step.

Definition of causal hallucination used in this paper:
  A model hallucinates causally when its stated reasoning implies answer X
  but it outputs answer Y (X ≠ Y).

Usage:
    python scripts/06_hallucination.py --config config.yaml [--model mistral] [--lang hausa]
"""

import argparse
import sys
import torch
from pathlib import Path

import pandas as pd
from tqdm import tqdm
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent))

from transformers import (
    AutoTokenizer, AutoModelForCausalLM, AutoModelForSeq2SeqLM, BitsAndBytesConfig,
)
from utils.model_utils import set_offline_env, get_model_path, resolve_llm_path
from utils.data_utils import load_config, load_jsonl, save_jsonl, batch_iter
from utils.eval_utils import (
    build_prompt, parse_answer, parse_cot_reasoning,
    apply_chat_template, COT_TEMPLATE, REPROMPT_TEMPLATE,
)


# ── Model loading (mirrors scripts/05_evaluate_llms.py) ───────────────────────

def get_bnb_config():
    """4-bit NF4 quantization config; returns None if bitsandbytes missing."""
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


def load_causal_model(model_cfg, device, hf_id):
    """Load a decoder-only causal LM with optional 4-bit quantization."""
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


def load_seq2seq_model(model_cfg, device, hf_id):
    """Load an encoder-decoder seq2seq model (e.g. mT0)."""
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


def load_model(model_key, model_cfg, device, cfg):
    """Dispatch to causal or seq2seq loader based on chat_template type."""
    hf_id = resolve_llm_path(cfg, model_key)
    if model_cfg["chat_template"] == "seq2seq":
        return load_seq2seq_model(model_cfg, device, hf_id), "seq2seq"
    else:
        return load_causal_model(model_cfg, device, hf_id), "causal"


def generate_causal(prompts, tokenizer, model, max_new_tokens, device):
    """Greedy decoding for causal LMs; strips the input prompt from output."""
    target_device = device if device != "auto" else next(model.parameters()).device
    inputs = tokenizer(
        prompts, return_tensors="pt",
        padding=True, truncation=True, max_length=1024,
    ).to(target_device)
    input_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.batch_decode(outputs[:, input_len:], skip_special_tokens=True)


def generate_seq2seq(prompts, tokenizer, model, max_new_tokens, device):
    """Greedy decoding for seq2seq models."""
    target_device = device if device != "auto" else next(model.parameters()).device
    inputs = tokenizer(
        prompts, return_tensors="pt",
        padding=True, truncation=True, max_length=512,
    ).to(target_device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    return tokenizer.batch_decode(outputs, skip_special_tokens=True)


def cot_inference_batch(
    items: list[dict],
    tokenizer,
    model,
    model_type: str,
    template_type: str,
    max_new_tokens: int,
    device: str,
    batch_size: int,
) -> list[dict]:
    """
    Run CoT inference on a batch of items.
    Returns list of dicts with cot_output, reasoning, cot_answer.
    """
    results = []

    for batch in tqdm(
        batch_iter(items, batch_size),
        total=(len(items) + batch_size - 1) // batch_size,
        desc="  CoT inference",
        leave=False,
    ):
        # Build CoT prompts
        cot_prompts = [
            apply_chat_template(
                build_prompt(item, mode="cot"),
                template_type, tokenizer
            )
            for item in batch
        ]

        if model_type == "seq2seq":
            outputs = generate_seq2seq(cot_prompts, tokenizer, model, max_new_tokens, device)
        else:
            outputs = generate_causal(cot_prompts, tokenizer, model, max_new_tokens, device)

        for item, output in zip(batch, outputs):
            reasoning = parse_cot_reasoning(output)
            cot_answer = parse_answer(output)
            results.append({
                "idx": item["idx"],
                "cot_output": output,
                "reasoning": reasoning,
                "cot_answer": cot_answer,
                "choice1": item["choice1"],
                "choice2": item["choice2"],
            })

    return results


def reprompt_batch(
    cot_results: list[dict],
    tokenizer,
    model,
    model_type: str,
    template_type: str,
    max_new_tokens: int,
    device: str,
    batch_size: int,
) -> list[dict]:
    """
    Re-prompt using only the reasoning extracted from CoT output.
    Returns list of dicts with reprompt_answer.
    """
    results = []

    for batch in tqdm(
        batch_iter(cot_results, batch_size),
        total=(len(cot_results) + batch_size - 1) // batch_size,
        desc="  Re-prompting",
        leave=False,
    ):
        reprompts = [
            apply_chat_template(
                REPROMPT_TEMPLATE.format(
                    reasoning=item["reasoning"],
                    choice1=item["choice1"],
                    choice2=item["choice2"],
                ),
                template_type, tokenizer
            )
            for item in batch
        ]

        if model_type == "seq2seq":
            outputs = generate_seq2seq(reprompts, tokenizer, model, max_new_tokens, device)
        else:
            outputs = generate_causal(reprompts, tokenizer, model, max_new_tokens, device)

        for item, output in zip(batch, outputs):
            reprompt_answer = parse_answer(output)
            results.append({
                **item,
                "reprompt_output": output,
                "reprompt_answer": reprompt_answer,
            })

    return results


def detect_hallucinations(
    cot_results: list[dict],
    original_preds: dict,   # idx → 0-shot direct prediction
    gold_labels: dict,      # idx → gold label
) -> pd.DataFrame:
    """
    Combine CoT and re-prompt results to classify each item.

    Hallucination types:
      - Type A (classic): cot_answer ≠ reprompt_answer (reasoning is inconsistent)
      - Type B (confident wrong): cot_answer == reprompt_answer but both wrong
      - Correct reasoning: cot_answer == reprompt_answer == gold_label
    """
    records = []
    for item in cot_results:
        idx = item["idx"]
        cot_ans = item["cot_answer"]
        rep_ans = item.get("reprompt_answer")
        gold = gold_labels.get(idx)
        direct = original_preds.get(idx)

        # Classify
        if cot_ans is None or rep_ans is None:
            hallucination_type = "abstention"
        elif cot_ans != rep_ans:
            hallucination_type = "type_A_inconsistent"  # reasoning contradicts answer
        elif cot_ans == rep_ans and cot_ans != gold:
            hallucination_type = "type_B_confident_wrong"  # consistent but wrong
        else:
            hallucination_type = "correct"

        is_hallucination = hallucination_type.startswith("type_A") or hallucination_type.startswith("type_B")

        records.append({
            "idx": idx,
            "gold_label": gold,
            "direct_answer": direct,
            "cot_answer": cot_ans,
            "reprompt_answer": rep_ans,
            "cot_correct": (cot_ans == gold) if cot_ans is not None else False,
            "reprompt_correct": (rep_ans == gold) if rep_ans is not None else False,
            "hallucination_type": hallucination_type,
            "is_hallucination": is_hallucination,
            "reasoning_excerpt": item["reasoning"][:300],
        })

    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--model", default=None)
    parser.add_argument("--lang", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_offline_env(cfg)
    translations_dir = Path(cfg["paths"]["translations_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    models_cfg = cfg["models"]
    languages_cfg = cfg["languages"]
    device = cfg["translation"]["device"]
    cot_max = cfg["hallucination"]["cot_max_new_tokens"]
    rep_max = cfg["hallucination"]["re_prompt_max_new_tokens"]
    batch_size = cfg["evaluation"]["batch_size"]

    if args.model:
        models_cfg = {args.model: models_cfg[args.model]}
    if args.lang:
        languages_cfg = {args.lang: languages_cfg[args.lang]}

    all_hallucination_rows = []

    for model_key, model_cfg in models_cfg.items():
        logger.info(f"\n{'='*60}\nHallucination analysis: {model_key}\n{'='*60}")

        (tokenizer, model), model_type = load_model(model_key, model_cfg, device, cfg)
        template_type = model_cfg["chat_template"]

        for lang_key, lang_cfg in languages_cfg.items():
            filtered_path = translations_dir / f"xcopa_{lang_key}_filtered.jsonl"
            if not filtered_path.exists():
                logger.warning(f"  [{lang_cfg['name']}] No filtered data, skipping")
                continue

            items = load_jsonl(filtered_path)
            lang_name = lang_cfg["name"]
            logger.info(f"\n  Language: {lang_name} ({len(items)} items)")

            # Load 0-shot direct predictions as reference
            direct_path = results_dir / f"preds_{model_key}_{lang_key}_0shot.jsonl"
            direct_preds_by_idx = {}
            if direct_path.exists():
                for p in load_jsonl(direct_path):
                    direct_preds_by_idx[p["idx"]] = p["prediction"]

            gold_by_idx = {item["idx"]: item["label"] for item in items}

            # Step 1: CoT inference
            cot_path = results_dir / f"cot_{model_key}_{lang_key}.jsonl"
            if cot_path.exists():
                logger.info("  Loading cached CoT results")
                cot_results = load_jsonl(cot_path)
            else:
                cot_results = cot_inference_batch(
                    items, tokenizer, model, model_type,
                    template_type, cot_max, device, batch_size
                )
                save_jsonl(cot_results, cot_path)

            # Step 2: Re-prompt
            reprompt_path = results_dir / f"reprompt_{model_key}_{lang_key}.jsonl"
            if reprompt_path.exists():
                logger.info("  Loading cached re-prompt results")
                reprompt_results = load_jsonl(reprompt_path)
            else:
                reprompt_results = reprompt_batch(
                    cot_results, tokenizer, model, model_type,
                    template_type, rep_max, device, batch_size
                )
                save_jsonl(reprompt_results, reprompt_path)

            # Step 3: Classify hallucinations
            hall_df = detect_hallucinations(reprompt_results, direct_preds_by_idx, gold_by_idx)

            # Compute rates
            n = len(hall_df)
            n_hall = hall_df["is_hallucination"].sum()
            type_counts = hall_df["hallucination_type"].value_counts().to_dict()

            logger.info(
                f"  [{model_key}|{lang_name}] "
                f"Hallucination rate: {n_hall}/{n} ({100*n_hall/n:.1f}%) | "
                f"Types: {type_counts}"
            )

            # Save per-item results
            hall_path = results_dir / f"hallucination_{model_key}_{lang_key}.csv"
            hall_df.to_csv(hall_path, index=False)

            # Aggregate for summary
            all_hallucination_rows.append({
                "model": model_key,
                "language": lang_key,
                "language_name": lang_name,
                "n_items": n,
                "n_hallucinations": int(n_hall),
                "hallucination_rate": round(n_hall / n, 4),
                **{f"n_{k}": v for k, v in type_counts.items()},
            })

        del model, tokenizer
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # Save summary
    summary_df = pd.DataFrame(all_hallucination_rows)
    summary_path = results_dir / "hallucination_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    logger.info(f"\nHallucination summary:\n{summary_df[['model','language_name','hallucination_rate']].to_string(index=False)}")
    logger.success(f"\nHallucination analysis complete. Results in: {results_dir}")


if __name__ == "__main__":
    main()
