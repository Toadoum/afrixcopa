"""
utils/model_utils.py
Centralised resolver for model and dataset paths.

In online mode  (offline: false in config):
  - Returns HuggingFace Hub IDs as-is
  - Datasets are loaded from Hub via load_dataset()

In offline mode (offline: true in config):
  - Returns local directory paths from offline_model_dirs
  - Datasets are loaded from disk via load_from_disk()
  - Sets HF_DATASETS_OFFLINE=1 and TRANSFORMERS_OFFLINE=1
    to prevent any accidental network calls

Usage in any script:
    from utils.model_utils import get_model_path, get_dataset, set_offline_env

    set_offline_env(cfg)              # call once at script start
    nllb_path = get_model_path(cfg, "nllb")
    tokenizer = AutoTokenizer.from_pretrained(nllb_path)
"""

import os
from pathlib import Path
from loguru import logger


def set_offline_env(cfg: dict) -> None:
    """
    If offline mode is enabled in config, set environment variables that
    prevent HuggingFace libraries from making any network calls.
    Call this at the very start of each script, before any imports that
    touch the HuggingFace hub.
    """
    if cfg.get("offline", False):
        os.environ["HF_DATASETS_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"
        logger.info("Offline mode: HF_DATASETS_OFFLINE=1, TRANSFORMERS_OFFLINE=1, HF_HUB_OFFLINE=1")
    else:
        # Ensure flags are not set from a previous run in the same shell
        for key in ["HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_OFFLINE"]:
            os.environ.pop(key, None)


def get_model_path(cfg: dict, key: str) -> str:
    """
    Return the model identifier to pass to from_pretrained() or equivalent.

    Online mode  → returns HuggingFace Hub ID (e.g. 'facebook/nllb-200-distilled-1.3B')
    Offline mode → returns absolute local path  (e.g. '/scratch/africopa/models/nllb-...')

    Args:
        cfg : loaded config dict
        key : one of the keys in offline_model_dirs
              ('nllb', 'comet', 'mistral', 'aya_8b', 'mt0_xl', 'afrollama', 'xglm')

    Special handling for LLMs: the hf_id comes from cfg['models'][key]['hf_id']
    For translation / quality models the id comes from the matching config section.
    """
    offline = cfg.get("offline", False)

    if not offline:
        # Return the Hub ID from the appropriate config section
        _hub_ids = {
            "nllb":      cfg["translation"]["model"],
            "comet":     cfg["quality"]["comet_model"],
            "flores":    "facebook/flores",
            "xcopa":     "xcopa",
        }
        # LLM keys
        if key in cfg.get("models", {}):
            return cfg["models"][key]["hf_id"]
        if key in _hub_ids:
            return _hub_ids[key]
        raise KeyError(f"Unknown model key for online mode: '{key}'")

    # Offline: resolve to absolute local path
    offline_dirs = cfg.get("offline_model_dirs", {})
    if key not in offline_dirs:
        raise KeyError(
            f"Key '{key}' not found in offline_model_dirs. "
            f"Available: {list(offline_dirs.keys())}"
        )
    local_path = Path(offline_dirs[key]).resolve()
    if not local_path.exists():
        raise FileNotFoundError(
            f"Offline model directory not found: {local_path}\n"
            f"Run  python scripts/00_download_offline.py  on a machine with internet "
            f"to download all required models."
        )
    return str(local_path)


def get_dataset(cfg: dict, dataset_key: str, subset: str = None, split: str = None):
    """
    Load a HuggingFace dataset in online or offline mode.

    Online  → load_dataset(hub_id, subset, split=split)
    Offline → load_from_disk(local_path / subset)[split]

    Args:
        cfg         : loaded config dict
        dataset_key : 'xcopa' | 'flores'
        subset      : dataset config/subset name (e.g. 'translation-sw', 'sw', 'all')
        split       : split name (e.g. 'test', 'devtest') or None for the full DatasetDict
    """
    from datasets import load_dataset, load_from_disk

    offline = cfg.get("offline", False)

    if not offline:
        hub_ids = {
            "xcopa":  "xcopa",
            "flores": "facebook/flores",
        }
        hub_id = hub_ids.get(dataset_key)
        if hub_id is None:
            raise ValueError(f"Unknown dataset key: '{dataset_key}'")

        ds = load_dataset(hub_id, subset, trust_remote_code=True)
        return ds[split] if split else ds

    # Offline mode: load from disk
    local_base = Path(get_model_path(cfg, dataset_key))

    # XCOPA is saved per-subset (e.g. models/xcopa/translation-sw/, models/xcopa/sw/)
    if dataset_key == "xcopa":
        if subset is None:
            raise ValueError("subset required for xcopa (e.g. 'translation-sw', 'sw')")
        local_path = local_base / subset
    else:
        local_path = local_base

    if not local_path.exists():
        raise FileNotFoundError(
            f"Offline dataset not found: {local_path}\n"
            f"Run scripts/00_download_offline.py to download it."
        )

    # Try save_to_disk format first (has dataset_dict.json or dataset_info.json)
    if (local_path / "dataset_dict.json").exists() or (local_path / "dataset_info.json").exists():
        ds = load_from_disk(str(local_path))
        return ds[split] if split else ds

    # Fallback: raw parquet files (e.g. floresp-v2.0-rc.3 release structure)
    parquet_files = list(local_path.glob("**/*.parquet"))
    if parquet_files:
        logger.info(f"  Loading {dataset_key} from raw parquet files in {local_path}")
        ds = load_dataset("parquet", data_dir=str(local_path), split=split)
        return ds

    # Last resort: try load_from_disk (some formats lack sentinel files)
    ds = load_from_disk(str(local_path))
    return ds[split] if split else ds


def resolve_llm_path(cfg: dict, model_key: str) -> str:
    """
    Convenience wrapper: return the path/id to use for loading an LLM.
    In offline mode, verifies the local directory exists and contains
    a config.json (basic sanity check).
    """
    path = get_model_path(cfg, model_key)

    if cfg.get("offline", False):
        config_json = Path(path) / "config.json"
        if not config_json.exists():
            raise FileNotFoundError(
                f"Model directory exists but config.json not found: {path}\n"
                f"The download may be incomplete. Re-run scripts/00_download_offline.py."
            )
        logger.info(f"  [{model_key}] Loading from local path: {path}")
    else:
        logger.info(f"  [{model_key}] Loading from HuggingFace Hub: {path}")

    return path
