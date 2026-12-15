"""
eda.py: exploratory analysis and diagnostic plots.

Author: Group 15: Zack Gao
Date: 2026-11
Purpose: Descriptive statistics, group summaries and every figure CardioRisk
         produces: histograms, box plots, bar charts, a correlation heatmap,
         linear-model residual diagnostics, ROC curves and an odds-ratio
         forest plot. Each plotting function returns the matplotlib Figure
"""

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from data_loader import BINARY_COLUMNS, CONTINUOUS_COLUMNS, OUTPUT_PATH, TARGET

FIGURE_DIR = f"{OUTPUT_PATH}/figures"

# Color themes
MUTED = "#808080"
AXIS = "#c0c0b0"
SURFACE = "#f0f0f0"
BLUE, ORANGE, RED = "#2070e0", "#e06030", "#e04040"
NEUTRAL = "#f0f0f0"

# Binary colors
GROUP_COLORS = {0: BLUE, 1: ORANGE}
GROUP_LABELS = {0: "No CHD", 1: "CHD"}


def save(fig: plt.Figure, out_dir, filename):
    """Save fig as a PNG in out_dir if a directory was given."""
    if out_dir is None:
        return
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / filename, dpi=150, bbox_inches="tight")


def grid(n, ncols: int = 4, cell = (3.2, 2.6)):
    """Create a grid of subplots big enough for n panels; hide the extras."""
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(cell[0] * ncols, cell[1] * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[n:]:
        ax.set_visible(False)
    return fig, axes


# Tables
def descriptive_stats(df: pd.DataFrame):
    """Count, mean, SD, quartiles, missing count"""
    num = df.select_dtypes("number")
    table = num.describe().T
    table["missing"] = num.isna().sum()
    return table.round(3)


def group_summary(df: pd.DataFrame, by = TARGET,
                  cols = CONTINUOUS_COLUMNS) -> pd.DataFrame:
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
        fig.suptitle("Distributions of numerical measurements", fontsize=13, y=1.01)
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
        fig.suptitle("Numerical measurements by 10-year CHD outcome", fontsize=13, y=1.01)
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
        sns.heatmap(corr, ax=ax, cmap="coolwarm", vmin=-1, vmax=1, center=0,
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
def plot_simple_regression(model, df, out_dir=None, alpha=0.05):
    """Scatter plot of a simple linear model with its fitted line and confidence band.

    Parameters:
        model (LinearRegressionModel): A fitted model with one feature.
        df (DataFrame): Data of the model's feature and target columns.
        out_dir (str, optional): Folder to save the PNG
        alpha (float): 1 - confidence level of the band around the line (0.05 = 95%).

    Raises:
        ValueError: If the model has more than one feature.
    """
    model.check_fitted()
    if len(model.features) != 1:
        raise ValueError("plot_simple_regression needs a model with exactly one feature.")
    x_col, y_col = model.features[0], model.target

    # Fitted line and its confidence band, evaluated on an even grid of x values
    x_grid = np.linspace(df[x_col].min(), df[x_col].max(), 200)
    design = model.add_intercept(x_grid.reshape(-1, 1))
    band = model.results.get_prediction(design).summary_frame(alpha=alpha)
    intercept, slope = model.coef

    with plt.rc_context():
        fig, ax = plt.subplots(figsize=(8, 5.5))
        ax.scatter(df[x_col], df[y_col], s=8, color=MUTED, alpha=0.25,
                   edgecolors="none", label="Participants")
        ax.fill_between(x_grid, band["mean_ci_lower"], band["mean_ci_upper"],
                        color=BLUE, alpha=0.2, linewidth=0,
                        label=f"{100 * (1 - alpha):.0f}% confidence band")
        ax.plot(x_grid, band["mean"], color=BLUE, linewidth=2, label="Fitted line")

        ax.grid(color=SURFACE, linewidth=0.5)
        ax.legend(loc="upper right")
        fig.tight_layout()
    save(fig, out_dir, f"simple_regression_{y_col}_{x_col}.png")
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
