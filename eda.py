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


if __name__ == "__main__":
    from data_loader import clean_data, load_data

    df = clean_data(load_data())
    print(descriptive_stats(df), end="\n\n")
    print(group_summary(df), end="\n\n")

    print("Figures written to", FIGURE_DIR)
