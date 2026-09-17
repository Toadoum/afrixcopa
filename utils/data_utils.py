"""
utils/data_utils.py
Shared data loading and I/O utilities for the AfriXCOPA pipeline.
"""

import json
import os
import jsonlines
import yaml
import pandas as pd
from pathlib import Path
from loguru import logger
from typing import Any


def _expand(obj: Any) -> Any:
    """
    Recursively expand ${VAR} and ~ in string values.

    Lets config files use ${AFRICOPA_ROOT} instead of hardcoded absolute
    paths, so the same config works on any machine. Set the variable before
    running, e.g.:

        export AFRICOPA_ROOT=/scratch/$USER/africopa

    An unset variable is left as-is so the resulting path fails loudly
    rather than silently resolving somewhere unexpected.
    """
    if isinstance(obj, str):
        return os.path.expanduser(os.path.expandvars(obj))
    if isinstance(obj, dict):
        return {k: _expand(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand(v) for v in obj]
    return obj


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg = _expand(cfg)

    # Warn early if a path still contains an unexpanded ${VAR}
    unexpanded = [
        f"{k}: {v}"
        for k, v in (cfg.get("paths") or {}).items()
        if isinstance(v, str) and "${" in v
    ] + [
        f"{k}: {v}"
        for k, v in (cfg.get("offline_model_dirs") or {}).items()
        if isinstance(v, str) and "${" in v
    ]
    if unexpanded:
        logger.warning(
            "Config contains unexpanded variables. Set AFRICOPA_ROOT "
            "(export AFRICOPA_ROOT=/path/to/africopa) before running:"
        )
        for line in unexpanded[:5]:
            logger.warning(f"  {line}")

    return cfg


def load_jsonl(path: str | Path) -> list[dict]:
    with jsonlines.open(path) as reader:
        return list(reader)


def save_jsonl(data: list[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with jsonlines.open(path, mode="w") as writer:
        writer.write_all(data)
    logger.info(f"Saved {len(data)} items → {path}")


def load_results(path: str | Path) -> pd.DataFrame:
    return pd.read_json(path, lines=True)


def save_results(df: pd.DataFrame, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_json(path, orient="records", lines=True)
    logger.info(f"Saved {len(df)} rows → {path}")


def xcopa_item_to_dict(item: dict) -> dict:
    """Normalize a XCOPA/COPA item to our internal format."""
    return {
        "idx": item.get("idx", item.get("id")),
        "premise": item["premise"],
        "choice1": item["choice1"],
        "choice2": item["choice2"],
        "question": item["question"],   # "cause" or "effect"
        "label": item["label"],         # 0 or 1 (correct choice index)
        "changed": item.get("changed", False),
    }


def batch_iter(lst: list, batch_size: int):
    """Yield successive batches from a list."""
    for i in range(0, len(lst), batch_size):
        yield lst[i : i + batch_size]
