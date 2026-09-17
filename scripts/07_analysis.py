"""
scripts/07_analysis.py
Final statistical analysis and paper-quality plots.

Analyses performed:
  1. Main results table: accuracy by model × language × shots
  2. RQ1: Regression — does MT quality (ChrF / COMET) predict LLM accuracy?
  3. RQ2: African-specialist vs. general multilingual model comparison
  4. RQ3: Hallucination rate × resource level correlation
  5. Question-type breakdown (cause vs. effect)
  6. Swahili validation: NLLB translations vs. XCOPA gold accuracy comparison

All plots are saved as PDF (for LaTeX inclusion) and PNG.

Usage:
    python scripts/07_analysis.py --config config.yaml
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
from statsmodels.formula.api import ols
import statsmodels.api as sm
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.model_utils import set_offline_env, get_model_path, resolve_llm_path
from utils.data_utils import load_config

# ── Plot style ────────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
PALETTE = sns.color_palette("colorblind")
FIG_DPI = 150


def savefig(fig, plots_dir: Path, name: str) -> None:
    for ext in ("pdf", "png"):
        path = plots_dir / f"{name}.{ext}"
        fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    logger.info(f"  Saved plot: {name}")
    plt.close(fig)


# ── RQ1: MT quality → accuracy regression ────────────────────────────────────

def item_level_coherence_regression(results_dir: Path, plots_dir: Path) -> None:
    """
    RQ1 — Item-level analysis:
    Does per-item round-trip edit distance predict per-item accuracy?

    Loads all 0-shot prediction files, filters to items with rt_edit_distance,
    then runs a logistic regression: correct ~ rt_edit_distance.
    This is the item-level complement to the language-level ChrF regression.
    """
    logger.info("\nItem-level coherence regression (edit distance → accuracy)")

    frames = []
    for path in results_dir.glob("preds_*_0shot.jsonl"):
        if "gold" in path.name:
            continue
        df = pd.read_json(path, lines=True)
        if "rt_edit_distance" in df.columns:
            frames.append(df[["rt_edit_distance", "correct", "language_name"]].dropna())

    if not frames:
        logger.warning("  No prediction files with rt_edit_distance found — skipping item-level regression")
        return

    combined = pd.concat(frames, ignore_index=True)
    combined["correct_int"] = combined["correct"].astype(int)
    logger.info(f"  Items with edit distance scores: {len(combined)}")

    # Logistic regression
    import statsmodels.formula.api as smf
    try:
        logit_model = smf.logit("correct_int ~ rt_edit_distance", data=combined).fit(disp=False)
        coef  = logit_model.params["rt_edit_distance"]
        pval  = logit_model.pvalues["rt_edit_distance"]
        logger.info(f"  Logit coef (edit_dist → correct): {coef:.4f}, p={pval:.4f}")
    except Exception as e:
        logger.warning(f"  Logistic regression failed: {e}")

    # Plot: edit distance vs. accuracy (binned)
    combined["dist_bin"] = pd.cut(combined["rt_edit_distance"], bins=10)
    bin_acc = combined.groupby("dist_bin", observed=True)["correct_int"].mean().reset_index()
    bin_acc["bin_mid"] = bin_acc["dist_bin"].apply(lambda x: x.mid)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(bin_acc["bin_mid"], bin_acc["correct_int"], marker="o", color=PALETTE[0], linewidth=2)
    ax.axhline(0.5, color="gray", linestyle=":", label="Chance")
    ax.set_xlabel("Round-trip edit distance (higher = less coherent translation)")
    ax.set_ylabel("Mean accuracy")
    ax.set_title("Item-Level MT Coherence vs. LLM Accuracy\n(all models × all languages, 0-shot)")
    ax.legend()
    plt.tight_layout()
    savefig(fig, plots_dir, "rq1_item_level_coherence_regression")


def swahili_nllb_vs_gold(results_dir: Path, plots_dir: Path) -> None:
    """
    Swahili validation analysis (Section 6.1 of paper):
    For each model, compare accuracy on NLLB-translated vs. XCOPA gold Swahili.
    The delta is a direct causal estimate of MT-induced incoherence cost.
    """
    logger.info("\nSwahili NLLB vs. gold comparison")

    records = []
    for gold_path in results_dir.glob("preds_*_swahili_gold_0shot.jsonl"):
        model_key = gold_path.name.replace("preds_", "").replace("_swahili_gold_0shot.jsonl", "")
        nllb_path = results_dir / f"preds_{model_key}_swahili_0shot.jsonl"
        if not nllb_path.exists():
            continue

        gold_df = pd.read_json(gold_path, lines=True)
        nllb_df = pd.read_json(nllb_path, lines=True)
        nllb_df = nllb_df[nllb_df.get("condition", "nllb") != "gold"]

        gold_acc = gold_df["correct"].mean()
        nllb_acc = nllb_df["correct"].mean()
        records.append({
            "model":    model_key,
            "nllb_acc": round(nllb_acc, 4),
            "gold_acc": round(gold_acc, 4),
            "delta":    round(gold_acc - nllb_acc, 4),
        })

    if not records:
        logger.info("  No Swahili gold comparison files found — skipping")
        return

    df = pd.DataFrame(records).sort_values("delta")
    logger.info(f"\n  Swahili NLLB vs. gold accuracy delta:\n{df.to_string(index=False)}")

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(df))
    width = 0.35
    ax.bar(x - width/2, df["nllb_acc"], width, label="NLLB translation", color=PALETTE[0])
    ax.bar(x + width/2, df["gold_acc"], width, label="XCOPA gold (human)", color=PALETTE[1])
    ax.set_xticks(x)
    ax.set_xticklabels(df["model"], rotation=20, ha="right")
    ax.axhline(0.5, color="gray", linestyle=":", label="Chance")
    ax.set_ylabel("Accuracy (0-shot)")
    ax.set_title("Swahili: NLLB Translation vs. XCOPA Human Translation\n(direct measure of MT causal incoherence cost)")
    ax.legend()
    plt.tight_layout()
    savefig(fig, plots_dir, "swahili_nllb_vs_gold")

    # Save delta table
    df.to_csv(plots_dir.parent / "results" / "swahili_nllb_gold_delta.csv", index=False)


def cause_effect_by_resource(acc_df: pd.DataFrame, quality_df: pd.DataFrame, plots_dir: Path) -> None:
    """
    Section 6.4 of paper:
    Does the cause/effect accuracy gap widen for lower-resource languages?
    Test with a 2-way interaction: question_type × chrf_bin → accuracy.
    """
    logger.info("\nCause/effect asymmetry × resource level interaction")

    subset = acc_df[acc_df["n_shots"] == 0].copy()
    if quality_df.empty:
        logger.warning("  No quality scores, skipping interaction analysis")
        return

    subset = subset.merge(quality_df[["language", "chrf"]], on="language", how="left")
    subset["cause_effect_gap"] = subset["cause_accuracy"] - subset["effect_accuracy"]

    if subset["chrf"].isna().all():
        logger.warning("  No ChrF scores available, skipping interaction")
        return

    # Correlate gap with ChrF across languages
    gap_by_lang = subset.groupby(["language_name", "chrf"])["cause_effect_gap"].mean().reset_index()
    if len(gap_by_lang) >= 3:
        r, p = stats.pearsonr(gap_by_lang["chrf"].dropna(), gap_by_lang["cause_effect_gap"].dropna())
        logger.info(f"  ChrF vs. cause/effect gap: r={r:.3f}, p={p:.4f}")
        logger.info(f"  (negative r = wider gap in lower-resource languages, as hypothesised)")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: cause vs. effect accuracy by language, ordered by ChrF
    lang_order = (
        subset.merge(quality_df[["language","chrf"]], on="language", how="left")
        .groupby("language_name")["chrf_x"].mean()
        .sort_values(ascending=False)
        .index.tolist()
    )
    melted = pd.melt(
        subset, id_vars=["language_name", "chrf"],
        value_vars=["cause_accuracy", "effect_accuracy"],
        var_name="q_type", value_name="accuracy",
    )
    melted["q_type"] = melted["q_type"].str.replace("_accuracy", "")
    sns.barplot(
        data=melted, x="language_name", y="accuracy",
        hue="q_type", order=lang_order,
        palette={"cause": PALETTE[0], "effect": PALETTE[1]},
        ax=axes[0], errorbar="sd",
    )
    axes[0].axhline(0.5, color="gray", linestyle=":", linewidth=1)
    axes[0].set_title("Cause vs. Effect Accuracy\n(ordered by MT quality, high → low)")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Accuracy")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].legend(title="Task type")

    # Right: cause/effect gap vs. ChrF scatter
    axes[1].scatter(gap_by_lang["chrf"], gap_by_lang["cause_effect_gap"], s=100, color=PALETTE[2])
    for _, row in gap_by_lang.iterrows():
        axes[1].annotate(row["language_name"], (row["chrf"], row["cause_effect_gap"]),
                         textcoords="offset points", xytext=(5, 3), fontsize=9)
    axes[1].axhline(0, color="black", linewidth=0.8, linestyle="--")
    axes[1].set_xlabel("ChrF++ (MT quality)")
    axes[1].set_ylabel("Cause acc. − Effect acc.")
    axes[1].set_title("Cause/Effect Gap vs. Language Resource Level")

    plt.tight_layout()
    savefig(fig, plots_dir, "cause_effect_resource_interaction")


def rq1_regression(acc_df: pd.DataFrame, quality_df: pd.DataFrame, plots_dir: Path) -> pd.DataFrame:
    """
    Merge accuracy with language-level MT quality scores.
    Run OLS regression: accuracy ~ chrf (and comet if available).
    """
    logger.info("\nRQ1: MT quality → LLM accuracy regression")

    # Average accuracy across models for each language (for the main regression)
    lang_acc = (
        acc_df[acc_df["n_shots"] == 0]
        .groupby("language")["overall_accuracy"]
        .mean()
        .reset_index()
        .rename(columns={"overall_accuracy": "mean_accuracy"})
    )

    merged = lang_acc.merge(quality_df[["language", "chrf", "comet"]], on="language")
    logger.info(f"  Data for regression:\n{merged.to_string(index=False)}")

    results = {}

    # ChrF regression
    if merged["chrf"].notna().sum() >= 3:
        slope, intercept, r, p, se = stats.linregress(merged["chrf"], merged["mean_accuracy"])
        results["chrf"] = {"slope": slope, "intercept": intercept, "r": r, "r2": r**2, "p": p}
        logger.info(f"  ChrF → Accuracy: r={r:.3f}, R²={r**2:.3f}, p={p:.4f}")

    # COMET regression (if available)
    if merged["comet"].notna().sum() >= 3:
        comet_data = merged.dropna(subset=["comet"])
        slope, intercept, r, p, se = stats.linregress(comet_data["comet"], comet_data["mean_accuracy"])
        results["comet"] = {"slope": slope, "intercept": intercept, "r": r, "r2": r**2, "p": p}
        logger.info(f"  COMET → Accuracy: r={r:.3f}, R²={r**2:.3f}, p={p:.4f}")

    # Plot: ChrF vs Accuracy scatter
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, metric in zip(axes, ["chrf", "comet"]):
        plot_data = merged.dropna(subset=[metric])
        if len(plot_data) < 2:
            ax.set_visible(False)
            continue

        x = plot_data[metric].values
        y = plot_data["mean_accuracy"].values
        langs = plot_data["language"].values

        ax.scatter(x, y, s=120, zorder=5, color=PALETTE[0])
        for xi, yi, lang in zip(x, y, langs):
            ax.annotate(lang, (xi, yi), textcoords="offset points", xytext=(5, 5), fontsize=10)

        # Regression line
        if metric in results:
            xline = np.linspace(x.min(), x.max(), 100)
            yline = results[metric]["slope"] * xline + results[metric]["intercept"]
            ax.plot(xline, yline, color=PALETTE[1], linestyle="--", linewidth=1.5)
            ax.set_title(
                f"{metric.upper()} vs. Accuracy\n"
                f"r={results[metric]['r']:.3f}, R²={results[metric]['r2']:.3f}, p={results[metric]['p']:.3f}"
            )

        ax.set_xlabel(f"{metric.upper()} score")
        ax.set_ylabel("Mean LLM accuracy (0-shot)")
        ax.axhline(0.5, color="gray", linestyle=":", linewidth=1, label="Chance (50%)")
        ax.legend(fontsize=9)

    fig.suptitle("RQ1: MT Quality as Predictor of LLM Causal Reasoning Accuracy", fontsize=13)
    plt.tight_layout()
    savefig(fig, plots_dir, "rq1_mt_quality_regression")

    return merged


# ── RQ2: Model comparison heatmap ────────────────────────────────────────────

def rq2_model_comparison(acc_df: pd.DataFrame, plots_dir: Path) -> None:
    logger.info("\nRQ2: Model comparison heatmap")

    for n_shots in [0, 3]:
        subset = acc_df[acc_df["n_shots"] == n_shots]
        pivot = subset.pivot_table(
            index="model", columns="language_name", values="overall_accuracy"
        )

        fig, ax = plt.subplots(figsize=(10, 5))
        sns.heatmap(
            pivot, annot=True, fmt=".3f", cmap="RdYlGn",
            vmin=0.4, vmax=0.9, linewidths=0.5, ax=ax,
            cbar_kws={"label": "Accuracy"},
        )
        ax.set_title(f"LLM Accuracy on AfriXCOPA — {n_shots}-shot")
        ax.set_xlabel("")
        ax.set_ylabel("Model")
        plt.tight_layout()
        savefig(fig, plots_dir, f"rq2_accuracy_heatmap_{n_shots}shot")


# ── RQ3: Hallucination × resource level ──────────────────────────────────────

def rq3_hallucination_analysis(
    hall_df: pd.DataFrame,
    quality_df: pd.DataFrame,
    plots_dir: Path,
) -> None:
    logger.info("\nRQ3: Hallucination rate vs. resource level")

    merged = hall_df.merge(quality_df[["language", "chrf"]], on="language", how="left")

    if merged.empty:
        logger.warning("  No hallucination data available, skipping RQ3")
        return

    # Aggregated by language
    lang_hall = (
        merged.groupby(["language", "language_name", "chrf"])["hallucination_rate"]
        .mean()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(lang_hall["chrf"], lang_hall["hallucination_rate"], s=120, color=PALETTE[2], zorder=5)
    for _, row in lang_hall.iterrows():
        ax.annotate(row["language_name"], (row["chrf"], row["hallucination_rate"]),
                    textcoords="offset points", xytext=(5, 5), fontsize=10)

    if len(lang_hall) >= 3:
        slope, intercept, r, p, _ = stats.linregress(
            lang_hall["chrf"].dropna(), lang_hall["hallucination_rate"].dropna()
        )
        xline = np.linspace(lang_hall["chrf"].min(), lang_hall["chrf"].max(), 100)
        ax.plot(xline, slope * xline + intercept, color=PALETTE[3], linestyle="--")
        ax.set_title(
            f"ChrF vs. Hallucination Rate\n"
            f"r={r:.3f}, p={p:.3f}  (lower ChrF → higher hallucination?)"
        )
    else:
        ax.set_title("ChrF vs. Mean Hallucination Rate")

    ax.set_xlabel("ChrF++ (MT quality proxy)")
    ax.set_ylabel("Mean hallucination rate")
    plt.tight_layout()
    savefig(fig, plots_dir, "rq3_hallucination_vs_quality")

    # Hallucination type breakdown (stacked bar)
    type_cols = [c for c in hall_df.columns if c.startswith("n_type")]
    if type_cols and not hall_df.empty:
        type_pivot = hall_df.set_index("language_name")[type_cols].fillna(0)
        type_pivot.columns = [c.replace("n_", "").replace("_", " ") for c in type_pivot.columns]
        fig, ax = plt.subplots(figsize=(9, 5))
        type_pivot.plot(kind="bar", stacked=True, ax=ax, colormap="Set2")
        ax.set_title("Hallucination Types by Language")
        ax.set_xlabel("")
        ax.set_ylabel("Count")
        ax.legend(title="Type", bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        savefig(fig, plots_dir, "rq3_hallucination_types")


# ── Cause vs. Effect breakdown ────────────────────────────────────────────────

def question_type_breakdown(acc_df: pd.DataFrame, plots_dir: Path) -> None:
    logger.info("\nQuestion-type breakdown (cause vs. effect)")

    subset = acc_df[acc_df["n_shots"] == 0]
    melted = pd.melt(
        subset,
        id_vars=["model", "language_name"],
        value_vars=["cause_accuracy", "effect_accuracy"],
        var_name="question_type",
        value_name="accuracy",
    )
    melted["question_type"] = melted["question_type"].str.replace("_accuracy", "")

    fig, ax = plt.subplots(figsize=(11, 5))
    sns.barplot(
        data=melted, x="language_name", y="accuracy",
        hue="question_type", palette={"cause": PALETTE[0], "effect": PALETTE[1]},
        ax=ax, errorbar="sd",
    )
    ax.axhline(0.5, color="gray", linestyle=":", label="Chance")
    ax.set_title("Cause vs. Effect Accuracy by Language (0-shot, all models)")
    ax.set_xlabel("")
    ax.set_ylabel("Accuracy")
    ax.legend(title="Question type")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    savefig(fig, plots_dir, "cause_vs_effect_breakdown")


# ── Few-shot gain ─────────────────────────────────────────────────────────────

def fewshot_gain_plot(acc_df: pd.DataFrame, plots_dir: Path) -> None:
    logger.info("\nFew-shot gain analysis")

    if 3 not in acc_df["n_shots"].unique():
        logger.info("  No 3-shot results available, skipping")
        return

    zero = acc_df[acc_df["n_shots"] == 0][["model", "language_name", "overall_accuracy"]].rename(
        columns={"overall_accuracy": "acc_0shot"})
    three = acc_df[acc_df["n_shots"] == 3][["model", "language_name", "overall_accuracy"]].rename(
        columns={"overall_accuracy": "acc_3shot"})
    merged = zero.merge(three, on=["model", "language_name"])
    merged["gain"] = merged["acc_3shot"] - merged["acc_0shot"]

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=merged, x="language_name", y="gain", hue="model", ax=ax)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Accuracy Gain from 0-shot to 3-shot by Language and Model")
    ax.set_xlabel("")
    ax.set_ylabel("Accuracy gain (3-shot − 0-shot)")
    ax.legend(title="Model", bbox_to_anchor=(1.05, 1))
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    savefig(fig, plots_dir, "fewshot_gain")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    results_dir = Path(cfg["paths"]["results_dir"])
    scores_dir = Path(cfg["paths"]["scores_dir"])
    plots_dir = Path(cfg["paths"]["plots_dir"])
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    acc_path = results_dir / "accuracy_summary.csv"
    quality_path = scores_dir / "language_quality_scores.csv"
    hall_path = results_dir / "hallucination_summary.csv"

    if not acc_path.exists():
        logger.error(f"Accuracy summary not found: {acc_path}. Run script 05 first.")
        sys.exit(1)

    acc_df = pd.read_csv(acc_path)
    logger.info(f"Loaded accuracy data: {len(acc_df)} rows")

    quality_df = pd.DataFrame()
    if quality_path.exists():
        quality_df = pd.read_csv(quality_path)
        logger.info(f"Loaded MT quality scores: {len(quality_df)} rows")
    else:
        logger.warning("MT quality scores not found, RQ1 analysis will be skipped")

    hall_df = pd.DataFrame()
    if hall_path.exists():
        hall_df = pd.read_csv(hall_path)
        logger.info(f"Loaded hallucination data: {len(hall_df)} rows")
    else:
        logger.warning("Hallucination summary not found, RQ3 analysis will be skipped")

    # ── Run analyses ──────────────────────────────────────────────────────────

    if not quality_df.empty:
        rq1_regression(acc_df, quality_df, plots_dir)
        item_level_coherence_regression(results_dir, plots_dir)
        cause_effect_by_resource(acc_df, quality_df, plots_dir)

    swahili_nllb_vs_gold(results_dir, plots_dir)
    rq2_model_comparison(acc_df, plots_dir)

    if not hall_df.empty and not quality_df.empty:
        rq3_hallucination_analysis(hall_df, quality_df, plots_dir)

    question_type_breakdown(acc_df, plots_dir)
    fewshot_gain_plot(acc_df, plots_dir)

    # ── Print LaTeX table ─────────────────────────────────────────────────────
    logger.info("\nGenerating LaTeX main results table...")
    pivot = acc_df[acc_df["n_shots"] == 0].pivot_table(
        index="model", columns="language_name", values="overall_accuracy"
    ).round(3)

    latex = pivot.to_latex(
        float_format="%.3f",
        caption="AfriXCOPA accuracy (0-shot) by model and language. Chance level = 0.500.",
        label="tab:main_results",
        bold_rows=True,
    )
    latex_path = results_dir / "main_results_table.tex"
    latex_path.write_text(latex)
    logger.info(f"  LaTeX table saved: {latex_path}")
    print(latex)

    logger.success(f"\nAll analyses complete. Plots in: {plots_dir}")


if __name__ == "__main__":
    main()
