"""
utils/eval_utils.py
Shared evaluation helpers: accuracy, prompt builders, answer parsers.
"""

import re
import numpy as np
from typing import Optional


# ── Prompt templates ──────────────────────────────────────────────────────────

DIRECT_TEMPLATE = """\
Read the following text and answer the question by choosing 1 or 2.

Premise: {premise}
Question: What is the most plausible {question}?
1. {choice1}
2. {choice2}

Answer (1 or 2):"""

COT_TEMPLATE = """\
Read the following text and answer the question.

Premise: {premise}
Question: What is the most plausible {question}?
1. {choice1}
2. {choice2}

Think step by step, then give your final answer as "Answer: 1" or "Answer: 2".

Reasoning:"""

REPROMPT_TEMPLATE = """\
Based only on the following reasoning, choose 1 or 2.

Reasoning: {reasoning}
Options:
1. {choice1}
2. {choice2}

Answer (1 or 2):"""

FEW_SHOT_EXAMPLE_EN = [
    {
        "premise": "The man turned on the fan.",
        "question": "effect",
        "choice1": "The house cooled down.",
        "choice2": "The house heated up.",
        "label": 1,  # choice1 is correct (1-indexed)
    },
    {
        "premise": "The girl received a trophy.",
        "question": "cause",
        "choice1": "She won a spelling contest.",
        "choice2": "She studied hard at school.",
        "label": 1,
    },
    {
        "premise": "The woman felt tired.",
        "question": "cause",
        "choice1": "She stayed up late.",
        "choice2": "She took a long nap.",
        "label": 1,
    },
]


def build_prompt(
    item: dict,
    mode: str = "direct",
    few_shot_examples: Optional[list[dict]] = None,
    language_name: str = "English",
) -> str:
    """
    Build evaluation prompt for a COPA item.

    Args:
        item: dict with keys premise, choice1, choice2, question
        mode: "direct" | "cot"
        few_shot_examples: list of dicts (same format as item + label key)
        language_name: for the system message
    """
    template = DIRECT_TEMPLATE if mode == "direct" else COT_TEMPLATE

    prefix = ""
    if few_shot_examples:
        examples = []
        for ex in few_shot_examples:
            ex_prompt = DIRECT_TEMPLATE.format(**ex)
            ex_answer = f" {ex['label']}"
            examples.append(ex_prompt + ex_answer)
        prefix = "\n\n".join(examples) + "\n\n"

    main = template.format(
        premise=item["premise"],
        question=item["question"],
        choice1=item["choice1"],
        choice2=item["choice2"],
    )
    return prefix + main


def parse_answer(text: str) -> Optional[int]:
    """
    Parse model output to 0 or 1 (0-indexed label).
    Looks for the first occurrence of '1' or '2' in the output.
    Returns None if unparseable.
    """
    text = text.strip()
    # Look for explicit "Answer: X" pattern first (CoT outputs)
    match = re.search(r"[Aa]nswer\s*[:：]\s*([12])", text)
    if match:
        return int(match.group(1)) - 1  # convert to 0-indexed

    # Look for standalone digit at the start
    match = re.match(r"^\s*([12])[\s\.\)\,]", text)
    if match:
        return int(match.group(1)) - 1

    # Last resort: find first digit 1 or 2
    match = re.search(r"\b([12])\b", text)
    if match:
        return int(match.group(1)) - 1

    return None


def parse_cot_reasoning(text: str) -> str:
    """Extract the reasoning portion before the final answer in CoT output."""
    # Strip everything after "Answer:" marker
    parts = re.split(r"[Aa]nswer\s*[:：]", text)
    return parts[0].strip() if len(parts) > 1 else text.strip()


def compute_accuracy(predictions: list[Optional[int]], labels: list[int]) -> dict:
    """Compute accuracy, abstention rate, and per-question-type accuracy."""
    assert len(predictions) == len(labels)
    total = len(labels)
    abstentions = sum(1 for p in predictions if p is None)
    valid = [(p, l) for p, l in zip(predictions, labels) if p is not None]
    correct = sum(1 for p, l in valid if p == l)

    return {
        "accuracy": correct / total,
        "accuracy_non_abstain": correct / len(valid) if valid else 0.0,
        "abstention_rate": abstentions / total,
        "n_total": total,
        "n_valid": len(valid),
        "n_correct": correct,
    }


def normalized_edit_distance(s1: str, s2: str) -> float:
    """Normalized edit distance between two strings (0 = identical, 1 = completely different)."""
    import editdistance
    max_len = max(len(s1), len(s2))
    if max_len == 0:
        return 0.0
    return editdistance.eval(s1, s2) / max_len


def apply_chat_template(prompt: str, template_type: str, tokenizer) -> str:
    """
    Apply the appropriate chat template to the raw prompt string.
    Works for mistral, aya, llama (instruct) and falls back to raw prompt
    for completion and seq2seq models.
    """
    if template_type in ("mistral", "llama", "aya"):
        messages = [{"role": "user", "content": prompt}]
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            return prompt
    # completion / seq2seq → use raw prompt
    return prompt
