"""
eda.py: exploratory analysis and diagnostic plots.

Author: Group 15: Zack Gao
Date: 2026-11
Purpose: Descriptive statistics, group summaries and every figure CardioRisk
         produces: histograms, box plots, bar charts, a correlation heatmap,
         linear-model residual diagnostics, ROC curves and an odds-ratio
         forest plot. Each plotting function returns the matplotlib Figure
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats

from data_loader import BINARY_COLUMNS, CONTINUOUS_COLUMNS, OUTPUT_PATH, TARGET

FIGURE_DIR = f"{OUTPUT_PATH}/figures"

# Color themes

MUTED = "#808080"
AXIS = "#c0c0b0"
SURFACE = "#f0f0f0"
BLUE, ORANGE, RED = "#2070e0", "#e06030", "#e04040"
NEUTRAL = "#f0f0f0"

#: Fixed colour per outcome group
GROUP_COLORS = {0: BLUE, 1: ORANGE}
GROUP_LABELS = {0: "No CHD", 1: "CHD"}

# Correlation theme
DIVERGING_CMAP = LinearSegmentedColormap.from_list("cardiorisk_div", [BLUE, NEUTRAL, RED])


def save(fig: plt.Figure, out_dir: str | Path | None, filename: str):
    """Save fig as a PNG in out_dir if a directory was given."""
    if out_dir is None:
        return
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / filename, dpi=150, bbox_inches="tight")


def grid(n: int, ncols: int = 4, cell: tuple[float, float] = (3.2, 2.6)):
    """Create a grid of subplots big enough for n panels; hide the extras."""
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(cell[0] * ncols, cell[1] * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[n:]:
        ax.set_visible(False)
    return fig, axes


# Tables
def descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Count, mean, SD, quartiles, missing count and skewness for numeric columns."""
    num = df.select_dtypes("number")
    table = num.describe().T
    table["missing"] = num.isna().sum()
    table["skew"] = num.skew()
    return table.round(3)


def group_summary(df: pd.DataFrame, by: str = TARGET,
                  cols: Iterable[str] = CONTINUOUS_COLUMNS) -> pd.DataFrame:
    """Mean of each variable by outcome group, plus a Welch t-test p-value."""
    cols = list(cols)
    means = df.groupby(by)[cols].mean().T
    means.columns = [f"mean ({by}={g})" for g in means.columns]
    groups = [g for _, g in df.groupby(by)]
    if len(groups) == 2:
        means["difference"] = means.iloc[:, 1] - means.iloc[:, 0]
        means["p_value"] = [stats.ttest_ind(groups[1][c], groups[0][c], equal_var=False,
                                            nan_policy="omit").pvalue for c in cols]
    return means.round(4)


# EDA figures
def plot_histograms(df, out_dir, cols=CONTINUOUS_COLUMNS, bins=30):
    """Histogram of each continuous variable."""
    cols = list(cols)
    with plt.rc_context():
        fig, axes = grid(len(cols))
        for ax, col in zip(axes, cols):
            ax.hist(df[col].dropna(), bins=bins, color=BLUE, edgecolor=SURFACE, linewidth=0.8)
            ax.set_title(col)
            ax.set_ylabel("Participants")
            ax.grid(axis="x", visible=False)
        fig.suptitle("Distributions of clinical measurements", fontsize=13, y=1.01)
        fig.tight_layout()
    save(fig, out_dir, "histograms.png")
    return fig


def plot_boxplots(df, out_dir, cols=CONTINUOUS_COLUMNS, by=TARGET):
    """Box plot of each continuous variable, split by 10-year CHD outcome."""
    cols = list(cols)
    levels = sorted(df[by].unique())
    palette = {lvl: GROUP_COLORS.get(lvl, MUTED) for lvl in levels}
    with plt.rc_context():
        fig, axes = grid(len(cols))
        for ax, col in zip(axes, cols):
            sns.boxplot(data=df, x=by, y=col, hue=by, order=levels, hue_order=levels,
                        palette=palette, saturation=1, legend=False, width=0.55, linecolor=MUTED,
                        linewidth=1, ax=ax,
                        medianprops={"linewidth": 1.5},
                        flierprops={"marker": "o", "markersize": 2.5, "alpha": 0.4,
                                    "markeredgecolor": "none", "markerfacecolor": MUTED})
            ax.set_xticks(range(len(levels)), [GROUP_LABELS.get(l, str(l)) for l in levels])
            ax.set(title=col, xlabel="", ylabel="")
            ax.grid(axis="x", visible=False)
        fig.suptitle("Clinical measurements by 10-year CHD outcome", fontsize=13, y=1.01)
        fig.tight_layout()
    save(fig, out_dir, "boxplots_by_chd.png")
    return fig


def plot_bar_charts(df, out_dir, cols=tuple(c for c in BINARY_COLUMNS if c != TARGET),
                    target=TARGET):
    """Bar chart of the 10-year CHD rate for each level of each binary risk factor."""
    cols = list(cols)
    with plt.rc_context():
        fig, axes = grid(len(cols), ncols=3)
        for ax, col in zip(axes, cols):
            rates = df.groupby(col)[target].mean() * 100
            counts = df.groupby(col).size()
            labels = ["No" if lvl == 0 else "Yes" for lvl in rates.index]
            if col == "male":
                labels = ["Female" if lvl == 0 else "Male" for lvl in rates.index]
            bars = ax.bar(labels, rates.values, color=BLUE, width=0.6)
            for bar, rate, n in zip(bars, rates.values, counts.values):
                ax.annotate(f"{rate:.1f}%\n(n={n:,})", (bar.get_x() + bar.get_width() / 2, rate),
                            xytext=(0, 3), textcoords="offset points", ha="center",
                            va="bottom", fontsize=7.5)
            ax.set_title(col)
            ax.set_ylabel("10-yr CHD rate (%)")
            ax.set_ylim(0, max(rates.max() * 1.35, 10))
            ax.grid(axis="x", visible=False)
        fig.suptitle("10-year CHD rate by binary risk factor", fontsize=13, y=1.01)
        fig.tight_layout()
    save(fig, out_dir, "chd_rate_by_factor.png")
    return fig


def plot_correlation_heatmap(df, out_dir=None, cols=None):
    """Pearson correlation heatmap"""
    cols = list(cols) if cols is not None else list(df.select_dtypes("number").columns)
    corr = df[cols].corr()
    with plt.rc_context():
        fig, ax = plt.subplots(figsize=(10, 8.5))
        # seaborn picks white or dark annotation text from each cell's luminance.
        sns.heatmap(corr, ax=ax, cmap=DIVERGING_CMAP, vmin=-1, vmax=1, center=0,
                    annot=True, fmt=".2f", annot_kws={"fontsize": 6.5},
                    square=True, linewidths=0.5, linecolor=SURFACE,
                    cbar_kws={"shrink": 0.8, "label": "Pearson r"})
        ax.tick_params(axis="x", rotation=45)
        plt.setp(ax.get_xticklabels(), ha="right", rotation_mode="anchor")
        ax.collections[0].colorbar.outline.set_visible(False)
        ax.set_title("Correlation matrix")
        fig.tight_layout()
    save(fig, out_dir, "correlation_heatmap.png")
    return fig


# Model figures
def plot_residual_diagnostics(model, out_dir, filename="residual_diagnostics.png"):
    """R-style 2x2 diagnostics for a fitted class: LinearRegressionModel.

    Residuals vs fitted, normal Q-Q, scale-location, residuals vs leverage.
    """
    fitted, resid = model.fitted_values_, model.residuals_
    std_resid, lev = model.std_residuals_, model.leverage_
    point = {"s": 8, "alpha": 0.35, "color": BLUE, "edgecolors": "none"}
    with plt.rc_context():
        fig, axes = plt.subplots(2, 2, figsize=(10, 8))
        ax = axes[0, 0]
        ax.scatter(fitted, resid, **point)
        ax.axhline(0, color=MUTED, linewidth=1, linestyle="--")
        ax.set(title="Residuals vs fitted", xlabel="Fitted values", ylabel="Residuals")

        ax = axes[0, 1]
        (osm, osr), (slope, intercept, _) = stats.probplot(std_resid, dist="norm")
        ax.scatter(osm, osr, **point)
        ax.plot(osm, slope * osm + intercept, color=ORANGE, linewidth=1.5)
        ax.set(title="Normal Q-Q", xlabel="Theoretical quantiles", ylabel="Standardized residuals")

        ax = axes[1, 0]
        root = np.sqrt(np.abs(std_resid))
        ax.scatter(fitted, root, **point)
        ax.set(title="Scale-location", xlabel="Fitted values", ylabel="√|standardized residuals|")

        ax = axes[1, 1]
        ax.scatter(lev, std_resid, **point)
        ax.axhline(0, color=MUTED, linewidth=1, linestyle="--")
        ax.set(title="Residuals vs leverage", xlabel="Leverage", ylabel="Standardized residuals")
        fig.suptitle(f"Residual diagnostics — {model.name if len(model.name) < 60 else model.target + ' model'}",
                     fontsize=12)
        fig.tight_layout()
    save(fig, out_dir, filename)
    return fig


def plot_roc_curves(curves, out_dir):
    """Plot ROC curves. curves maps label (fpr, tpr, auc)"""
    palette = [BLUE, ORANGE, "#1baf7a", "#eda100"]
    with plt.rc_context():
        fig, ax = plt.subplots(figsize=(5.5, 5))
        ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1, linestyle="--", label="Chance (AUC = 0.50)")
        for color, (label, (fpr, tpr, auc)) in zip(palette, curves.items()):
            ax.plot(fpr, tpr, color=color, label=f"{label} (AUC = {auc:.3f})")
        ax.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="False-positive rate (1 − specificity)",
               ylabel="True-positive rate (sensitivity)", title="ROC curve — 10-year CHD")
        ax.legend(loc="lower right")
        fig.tight_layout()
    save(fig, out_dir, "roc_curve.png")
    return fig


def plot_odds_ratios(table: pd.DataFrame, out_dir):
    """Forest plot of odds ratios with confidence intervals (log scale)."""
    low_col = next(c for c in table.columns if c.endswith("_low"))
    high_col = next(c for c in table.columns if c.endswith("_high"))
    tbl = table.sort_values("odds_ratio")
    y = np.arange(len(tbl))
    with plt.rc_context():
        fig, ax = plt.subplots(figsize=(7, 0.45 * len(tbl) + 1.5))
        ax.axvline(1, color=MUTED, linewidth=1, linestyle="--")
        ax.hlines(y, tbl[low_col], tbl[high_col], color=BLUE, linewidth=2)
        ax.scatter(tbl["odds_ratio"], y, s=36, color=BLUE, edgecolors=SURFACE, linewidths=1.5, zorder=3)
        ax.set_xscale("log")
        ax.set_yticks(y, tbl.index)
        ax.grid(axis="y", visible=False)
        ax.set(xlabel="Odds ratio per one-unit increase (log scale)",
               title="Odds ratios for 10-year CHD (95% CI)")
        fig.tight_layout()
    save(fig, out_dir, "odds_ratios.png")
    return fig


if __name__ == "__main__":
    from data_loader import clean_data, load_data

    df = clean_data(load_data())
    print(descriptive_stats(df), end="\n\n")
    print(group_summary(df), end="\n\n")

    plot_histograms(df, FIGURE_DIR)
    plot_boxplots(df, FIGURE_DIR)
    plot_bar_charts(df, FIGURE_DIR)
    plot_correlation_heatmap(df, FIGURE_DIR)
    print("Figures written to", FIGURE_DIR)
