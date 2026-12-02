"""Generate publication-quality PNG figures from saved clock evaluation results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)


def _format_gene_label(row: pd.Series) -> str:
    raw = str(row.get("UCSC_RefGene_Name", "")).strip()
    if raw and raw.lower() != "nan":
        genes = [g for g in raw.split(";") if g]
        uniq = list(dict.fromkeys(genes))
        gene_str = uniq[0] if uniq else "intergenic"
    else:
        gene_str = "intergenic"
    marks = ""
    if bool(row.get("in_horvath2013", False)):
        marks += "H"
    if bool(row.get("in_hannum2013", False)):
        marks += "N"
    suffix = f" [{marks}]" if marks else ""
    return f"{row['cpg_id']} ({gene_str}){suffix}"


def plot_clock_comparison(test_df: pd.DataFrame, summary: dict) -> None:
    """Plot predicted vs chronological age on external test GSE87571 for 3 clocks."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), sharex=True, sharey=True)
    cov = summary["published_clock_coverage"]["gse87571"]
    horvath_cov = cov["horvath2013"]
    hannum_cov = cov["hannum"]
    panels = [
        ("ElasticNet (Ours)", "pred_elasticnet", "Elastic Net (Trained on GSE40279)"),
        (
            "Horvath 2013 (pyaging)",
            "pred_horvath2013",
            f"Horvath 2013 ({horvath_cov['present_cpgs']}/{horvath_cov['total_cpgs']} CpGs)",
        ),
        (
            "Hannum 2013 (pyaging)",
            "pred_hannum",
            f"Hannum 2013 ({hannum_cov['present_cpgs']}/{hannum_cov['total_cpgs']} probes)",
        ),
    ]
    sex_palette = {"Female": "#0072B2", "Male": "#D55E00"}
    y_true = test_df["age"].to_numpy(dtype=np.float64)

    all_preds = np.concatenate([test_df[col].to_numpy() for _, col, _ in panels])
    lims = [min(y_true.min(), all_preds.min()) - 4, max(y_true.max(), all_preds.max()) + 4]

    for ax, (key, col, title) in zip(axes, panels):
        m = summary["external_test_metrics"][key]
        for sex, color in sex_palette.items():
            sub = test_df[test_df["sex"] == sex]
            ax.scatter(
                sub["age"],
                sub[col],
                s=16,
                alpha=0.55,
                color=color,
                edgecolors="none",
                label=sex,
            )

        ax.plot(lims, lims, "--", color="#444444", linewidth=1.2, label="Identity (y = x)")
        xs = np.linspace(y_true.min(), y_true.max(), 100)
        ax.plot(
            xs,
            m["slope"] * xs + m["intercept"],
            "-",
            color="#111111",
            linewidth=1.8,
            label="OLS fit",
        )
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_title(title, fontweight="bold", pad=8)
        ax.set_xlabel("Chronological Age (years)")

        text_box = (
            f"Raw MAE = {m['mae']:.2f} [{m['mae_ci_low']:.2f}, {m['mae_ci_high']:.2f}] y\n"
            f"Recal. MAE (test OOF) = {m['recal_mae']:.2f} [{m['recal_mae_ci_low']:.2f}, {m['recal_mae_ci_high']:.2f}] y\n"
            f"r = {m['pearson_r']:.3f} [{m['pearson_r_ci_low']:.3f}, {m['pearson_r_ci_high']:.3f}]\n"
            f"Bias = {m['bias']:+.2f} y | Slope = {m['slope']:.2f}"
        )
        ax.text(
            0.04,
            0.96,
            text_box,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=9.2,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.9, "edgecolor": "#cccccc"},
        )

    axes[0].set_ylabel("Predicted Epigenetic Age (years)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(
        f"External Validation on Whole Blood Cohort GSE87571 (n = {len(test_df)})",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.08, 1.0, 0.94])
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=True, bbox_to_anchor=(0.5, 0.01))
    fig.savefig(FIGURES_DIR / "clock_comparison_test.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_age_acceleration_by_sex(test_df: pd.DataFrame, sex_df: pd.DataFrame) -> None:
    """Plot AgeAccel residual distribution by sex and cross-clock Male-Female differences."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0), gridspec_kw={"width_ratios": [1.05, 1.15]})

    sex_palette = {"Female": "#0072B2", "Male": "#D55E00"}
    order = ["Female", "Male"]
    sns.boxplot(
        data=test_df,
        x="sex",
        y="age_accel_elasticnet",
        order=order,
        palette=sex_palette,
        hue="sex",
        legend=False,
        width=0.48,
        showfliers=False,
        boxprops={"alpha": 0.65},
        ax=ax1,
    )
    rng = np.random.default_rng(42)
    for i, sex in enumerate(order):
        vals = test_df.loc[test_df["sex"] == sex, "age_accel_elasticnet"].to_numpy()
        jitter = rng.normal(0, 0.07, size=len(vals))
        ax1.scatter(i + jitter, vals, s=11, alpha=0.45, color=sex_palette[sex], edgecolors="none")

    ax1.axhline(0.0, linestyle="--", color="#555555", linewidth=1.1)
    row_en = sex_df[
        (sex_df["cohort"] == "GSE87571 (External Test)")
        & (sex_df["clock"] == "ElasticNet (Ours)")
        & (sex_df["metric"] == "AgeAccel (Unadjusted)")
    ].iloc[0]
    ax1.set_title("A. Elastic Net Age Acceleration by Sex (GSE87571)", fontweight="bold", pad=8)
    ax1.set_xlabel("")
    ax1.set_ylabel("Age Acceleration Residual (years)")
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels([f"Female\n(n={int(row_en['n_female'])})", f"Male\n(n={int(row_en['n_male'])})"])
    ax1.text(
        0.04,
        0.96,
        (
            f"Male - Female = {row_en['diff_male_minus_female']:+.2f} y "
            f"[{row_en['diff_ci_low']:+.2f}, {row_en['diff_ci_high']:+.2f}]\n"
            f"Welch t = {row_en['welch_t']:.2f}, p = {row_en['welch_p']:.2e}\n"
            f"Mann-Whitney p = {row_en['mannwhitney_p']:.2e}\n"
            f"Cohen's d = {row_en['cohens_d']:.2f}"
        ),
        transform=ax1.transAxes,
        va="top",
        ha="left",
        fontsize=9.2,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.9, "edgecolor": "#cccccc"},
    )

    # Panel B: Forest plot across clocks, cohorts, and AgeAccel vs IEAA (all ages)
    plot_rows = sex_df[sex_df["cohort"].isin(["GSE87571 (External Test)", "GSE40279 (OOF CV)"])].copy()
    plot_rows["label"] = plot_rows.apply(
        lambda r: f"{r['clock']} ({r['cohort'].split(' ')[0]})\n{r['metric']}", axis=1
    )
    plot_rows = plot_rows.iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(plot_rows))

    ax2.axvline(0.0, linestyle="--", color="#555555", linewidth=1.1)
    for idx, r in plot_rows.iterrows():
        if "GSE40279" in r["cohort"]:
            color = "#7F7F7F"
        elif "IEAA" in r["metric"]:
            color = "#0072B2"
        else:
            color = "#009E73"
        ax2.errorbar(
            r["diff_male_minus_female"],
            idx,
            xerr=[[r["diff_male_minus_female"] - r["diff_ci_low"]], [r["diff_ci_high"] - r["diff_male_minus_female"]]],
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=2.0,
            capsize=4,
            markersize=6.5,
        )
        ax2.text(
            r["diff_ci_high"] + 0.12,
            idx,
            f"{r['diff_male_minus_female']:+.2f} [{r['diff_ci_low']:+.2f}, {r['diff_ci_high']:+.2f}] y",
            va="center",
            fontsize=8.2,
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(plot_rows["label"], fontsize=8.4)
    x_min = min(-0.9, plot_rows["diff_ci_low"].min() - 0.3)
    x_max = plot_rows["diff_ci_high"].max() + 2.6
    ax2.set_xlim(x_min, x_max)
    ax2.set_xlabel("Mean Male - Female Difference (years, 95% bootstrap CI)")
    ax2.set_title("B. Sex Difference: Unadjusted vs. Cell-Adjusted (IEAA)", fontweight="bold", pad=8)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "age_acceleration_by_sex.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_top_cpgs_and_cv(oof_df: pd.DataFrame, top_cpgs: pd.DataFrame, summary: dict) -> None:
    """Plot top 20 Elastic Net CpG weights and GSE40279 5-fold OOF CV scatter."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.8), gridspec_kw={"width_ratios": [1.15, 1.0]})

    top20 = top_cpgs.head(20).iloc[::-1].copy()
    top20["label"] = top20.apply(_format_gene_label, axis=1)
    colors = ["#D55E00" if c > 0 else "#0072B2" for c in top20["coef_standardized"]]

    ax1.barh(top20["label"], top20["coef_standardized"], color=colors, alpha=0.88)
    ax1.axvline(0.0, color="#333333", linewidth=1.0)
    ax1.set_xlabel("Standardized Elastic Net Coefficient (years / SD)")
    ax1.set_title("A. Top 20 Selected CpGs (H=Horvath, N=Hannum)", fontweight="bold", pad=8)
    ax1.tick_params(axis="y", labelsize=8.8)

    # Panel B: GSE40279 OOF CV
    m = summary["train_reference_metrics"]["ElasticNet (OOF CV)"]
    y_true = oof_df["age"].to_numpy(dtype=np.float64)
    y_pred = oof_df["pred_elasticnet_oof"].to_numpy(dtype=np.float64)
    lims = [min(y_true.min(), y_pred.min()) - 4, max(y_true.max(), y_pred.max()) + 4]

    ax2.scatter(y_true, y_pred, s=16, alpha=0.55, color="#009E73", edgecolors="none", label="OOF predictions")
    ax2.plot(lims, lims, "--", color="#444444", linewidth=1.2, label="Identity (y = x)")
    xs = np.linspace(y_true.min(), y_true.max(), 100)
    ax2.plot(xs, m["slope"] * xs + m["intercept"], "-", color="#111111", linewidth=1.8, label="OLS fit")
    ax2.set_xlim(lims)
    ax2.set_ylim(lims)
    ax2.set_xlabel("Chronological Age (years)")
    ax2.set_ylabel("Out-of-Fold Predicted Age (years)")
    ax2.set_title(f"B. GSE40279 5-Fold Nested CV (n = {len(oof_df)})", fontweight="bold", pad=8)
    ax2.legend(loc="lower right", frameon=True)
    ax2.text(
        0.04,
        0.96,
        (
            f"OOF MAE = {m['mae']:.2f} [{m['mae_ci_low']:.2f}, {m['mae_ci_high']:.2f}] y\n"
            f"OOF r = {m['pearson_r']:.3f} [{m['pearson_r_ci_low']:.3f}, {m['pearson_r_ci_high']:.3f}]\n"
            f"Final CpGs = {summary['final_model']['n_nonzero_cpgs']} "
            f"(l1={summary['final_model']['l1_ratio']}, alpha={summary['final_model']['alpha']:.3f})"
        ),
        transform=ax2.transAxes,
        va="top",
        ha="left",
        fontsize=9.2,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.9, "edgecolor": "#cccccc"},
    )

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "top_cpgs_and_cv.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads((RESULTS_DIR / "metrics_summary.json").read_text(encoding="utf-8"))
    oof_df = pd.read_csv(RESULTS_DIR / "gse40279_oof_predictions.csv")
    test_df = pd.read_csv(RESULTS_DIR / "gse87571_test_predictions.csv")
    sex_df = pd.read_csv(RESULTS_DIR / "age_acceleration_sex_tests.csv")
    top_cpgs = pd.read_csv(RESULTS_DIR / "model_top_cpgs.csv")

    plot_clock_comparison(test_df, summary)
    plot_age_acceleration_by_sex(test_df, sex_df)
    plot_top_cpgs_and_cv(oof_df, top_cpgs, summary)
    print(f"[done] Figures written to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
