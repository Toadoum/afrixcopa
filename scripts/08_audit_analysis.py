"""
scripts/08_audit_analysis.py
Human audit analysis: does the round-trip NED filter catch causal inversions?

This script reproduces the central negative finding of the paper. It takes a
human audit CSV (one row per audited item) and computes:

  1. Inversion rate with a Wilson score 95% confidence interval
     (Wilson, not Wald: at n < ~40 the Wald interval undercovers badly)
  2. Fisher exact test of the observed inversion count against a null
     inversion rate (default 5%, a plausible expert-translation error rate)
  3. Mann-Whitney U test comparing NED between preserved and inverted items
     (non-parametric: NED is bounded in [0,1] and cannot be normal)
  4. A strip plot of NED by preservation status

Input CSV must have columns:
    item_id, lang, ned, gold_label, annotator_choice
where gold_label and annotator_choice are both in {0, 1} (0 = choice1).
An item counts as inverted when annotator_choice != gold_label.

A template is written on first run if the file is missing.

Usage:
    python scripts/08_audit_analysis.py --config config.yaml
    python scripts/08_audit_analysis.py --config config.yaml --null-rate 0.05
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.data_utils import load_config

sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)

REQUIRED_COLUMNS = ["item_id", "lang", "ned", "gold_label", "annotator_choice"]


# ── Statistics ────────────────────────────────────────────────────────────────

def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """
    Wilson score confidence interval for a binomial proportion.

    Preferred over the Wald interval at small n: Wald undercovers badly and
    can produce bounds outside [0, 1]. See Brown, Cai & DasGupta (2001).
    """
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def binomial_tail_pvalue(k: int, n: int, p0: float) -> float:
    """
    One-sided exact binomial tail: P(X >= k) under X ~ Binomial(n, p0).

    Used instead of chi-square goodness-of-fit because the expected count
    under the null (n * p0) falls below 5, which violates the chi-square
    asymptotic assumption.
    """
    return float(stats.binom.sf(k - 1, n, p0))


def analyse_language(df: pd.DataFrame, lang: str, null_rate: float) -> dict:
    """Compute all audit statistics for one language."""
    sub = df[df["lang"] == lang]
    n = len(sub)
    inverted_mask = sub["annotator_choice"] != sub["gold_label"]
    k = int(inverted_mask.sum())

    rate = k / n if n else float("nan")
    lo, hi = wilson_interval(k, n)
    p_exact = binomial_tail_pvalue(k, n, null_rate)

    ned_preserved = sub.loc[~inverted_mask, "ned"].to_numpy(dtype=float)
    ned_inverted = sub.loc[inverted_mask, "ned"].to_numpy(dtype=float)

    if len(ned_preserved) > 0 and len(ned_inverted) > 0:
        u_stat, p_mw = stats.mannwhitneyu(
            ned_preserved, ned_inverted, alternative="two-sided"
        )
    else:
        u_stat, p_mw = float("nan"), float("nan")

    return {
        "lang": lang,
        "n_audited": n,
        "n_inverted": k,
        "inversion_rate": round(rate, 4),
        "wilson_lo": round(lo, 4),
        "wilson_hi": round(hi, 4),
        "null_rate": null_rate,
        "fisher_exact_p": p_exact,
        "mean_ned_preserved": round(float(ned_preserved.mean()), 4) if len(ned_preserved) else None,
        "mean_ned_inverted": round(float(ned_inverted.mean()), 4) if len(ned_inverted) else None,
        "mannwhitney_u": float(u_stat),
        "mannwhitney_p": float(p_mw),
    }


# ── Plot ──────────────────────────────────────────────────────────────────────

def plot_ned_by_status(df: pd.DataFrame, out_dir: Path) -> None:
    """Strip plot of NED split by preservation status, per language."""
    plot_df = df.copy()
    plot_df["status"] = np.where(
        plot_df["annotator_choice"] != plot_df["gold_label"],
        "Inverted",
        "Preserved",
    )

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.stripplot(
        data=plot_df, x="status", y="ned", hue="lang",
        jitter=0.22, alpha=0.75, size=7, ax=ax,
    )
    sns.boxplot(
        data=plot_df, x="status", y="ned",
        showfliers=False, width=0.45, boxprops=dict(alpha=0.20), ax=ax,
    )
    ax.set_xlabel("")
    ax.set_ylabel("Round-trip NED (premise)")
    ax.set_title("NED does not separate inverted from preserved items")
    ax.legend(title="Language", fontsize=8, title_fontsize=9)
    fig.tight_layout()

    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"audit_ned_by_status.{ext}", dpi=200)
    plt.close(fig)
    logger.info(f"  Saved plot: {out_dir / 'audit_ned_by_status.pdf'}")


# ── Template ──────────────────────────────────────────────────────────────────

def write_template(path: Path) -> None:
    """Write an empty audit CSV with the expected header."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=REQUIRED_COLUMNS).to_csv(path, index=False)
    logger.warning(f"Audit file not found. Wrote a blank template to: {path}")
    logger.warning(
        "Fill one row per audited item. gold_label and annotator_choice "
        "are 0 (choice1) or 1 (choice2); an item is inverted when they differ."
    )


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Human audit analysis")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--audit-file", default=None,
        help="Path to audit CSV (default: outputs/audit/human_audit.csv)",
    )
    parser.add_argument(
        "--null-rate", type=float, default=0.05,
        help="Null inversion rate for the exact test (default: 0.05)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_root = Path(cfg.get("output_dir", "outputs"))
    audit_path = Path(args.audit_file) if args.audit_file \
        else out_root / "audit" / "human_audit.csv"
    results_dir = out_root / "results"
    plots_dir = out_root / "plots"
    results_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    if not audit_path.exists():
        write_template(audit_path)
        sys.exit(1)

    df = pd.read_csv(audit_path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        logger.error(f"Audit file is missing required columns: {missing}")
        sys.exit(1)

    df = df.dropna(subset=REQUIRED_COLUMNS)
    if df.empty:
        logger.error(f"Audit file has no complete rows: {audit_path}")
        sys.exit(1)

    logger.info(f"Loaded {len(df)} audited items from {audit_path}")

    rows = [
        analyse_language(df, lang, args.null_rate)
        for lang in sorted(df["lang"].unique())
    ]
    summary = pd.DataFrame(rows)

    out_csv = results_dir / "audit_summary.csv"
    summary.to_csv(out_csv, index=False)

    for r in rows:
        logger.info("")
        logger.info(f"=== {r['lang']} ({r['n_audited']} items) ===")
        logger.info(
            f"  Inversions      : {r['n_inverted']}/{r['n_audited']} "
            f"= {r['inversion_rate']:.1%}"
        )
        logger.info(
            f"  Wilson 95% CI   : "
            f"[{r['wilson_lo']:.1%}, {r['wilson_hi']:.1%}]"
        )
        logger.info(
            f"  Exact test      : p = {r['fisher_exact_p']:.3e} "
            f"(null rate {r['null_rate']:.0%})"
        )
        logger.info(
            f"  Mean NED        : {r['mean_ned_preserved']} preserved "
            f"vs. {r['mean_ned_inverted']} inverted"
        )
        logger.info(
            f"  Mann-Whitney    : U = {r['mannwhitney_u']:.1f}, "
            f"p = {r['mannwhitney_p']:.3f}"
        )
        if not np.isnan(r["mannwhitney_p"]) and r["mannwhitney_p"] > 0.05:
            logger.info("  -> NED does not predict causal inversion.")

    plot_ned_by_status(df, plots_dir)

    logger.info("")
    logger.info(f"Audit summary written to {out_csv}")


if __name__ == "__main__":
    main()
