"""
data_loader.py — load, validate and clean the Framingham Heart Study CSV.

Author: Group 15
Date finished: 2026-11
Purpose: Reads the raw Framingham CSV,
         checks that it has the expected schema
         Removes physiologically implausible records and fills missing values with medians
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# Constants
# Paths are relative to the working directory: run scripts, pytest and the
# notebook from the project root.
DATASET_PATH = "../dataset/fhs.csv"
OUTPUT_PATH = "../output"

TARGET = "TenYearCHD"

# Required column schema
REQUIRED_COLUMNS = (
    "male", "age", "education", "currentSmoker", "cigsPerDay", "BPMeds",
    "prevalentStroke", "prevalentHyp", "diabetes", "totChol", "sysBP",
    "diaBP", "BMI", "heartRate", "glucose", TARGET,
)

# All predictors
PREDICTORS = tuple(c for c in REQUIRED_COLUMNS if c != TARGET)

# Binary columns
BINARY_COLUMNS = (
    "male", "currentSmoker", "BPMeds", "prevalentStroke", "prevalentHyp",
    "diabetes", TARGET,
)

# Continuous
CONTINUOUS_COLUMNS = (
    "age", "cigsPerDay", "totChol", "sysBP", "diaBP", "BMI", "heartRate", "glucose",
)

# Physiologically plausible (low, high) range for each column
VALID_RANGES = {
    "age": (20, 100),
    "education": (1, 4),
    "cigsPerDay": (0, 100),
    "totChol": (80, 700),        # mg/dL
    "sysBP": (60, 300),          # mmHg
    "diaBP": (30, 200),          # mmHg
    "BMI": (10, 70),             # kg/m^2
    "heartRate": (30, 220),      # beats/min
    "glucose": (40, 500),        # mg/dL
    **{col: (0, 1) for col in BINARY_COLUMNS},
}


class DataValidationError(Exception):
    """Raised when a dataset does not match the expected Framingham schema."""


# ======== Loading and validation ========

def load_data(path = DATASET_PATH):
    """Read the Framingham CSV and check that every required column is present.

    Parameters
    ----------
    path : str or Path
        Location of the CSV file. Defaults to ``dataset/fhs.csv``.

    Returns
    -------
    pandas.DataFrame
        The raw (uncleaned) data.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    DataValidationError
        If the file is empty or lacks required columns.
    """

    try:
        df = pd.read_csv(path, na_values=["NA", ""])
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError(f"Data file is empty: {path}") from exc

    validate_columns(df)
    return df


def validate_columns(df, required = REQUIRED_COLUMNS):
    """Raise :class:`DataValidationError` if ``df`` is missing any required column."""
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise DataValidationError(f"Missing required column(s): {', '.join(missing)}")
    if df.empty:
        raise DataValidationError("The dataset has no rows.")


def missing_value_report(df: pd.DataFrame) -> pd.DataFrame:
    """Return a table of missing-value counts and percentages, largest first."""
    counts = df.isna().sum()
    report = pd.DataFrame({
        "n_missing": counts,
        "pct_missing": (counts / len(df) * 100).round(2),
    })
    return report[report["n_missing"] > 0].sort_values("n_missing", ascending=False)


def find_invalid_rows(df: pd.DataFrame,
                      ranges: dict[str, tuple[float, float]] = VALID_RANGES) -> pd.Series:
    """Return a boolean mask marking rows with at least one implausible value.

    A row is invalid when diastolic pressure is not below systolic pressure.
    """
    invalid = pd.Series(False, index=df.index)
    for col, (low, high) in ranges.items():
        if col not in df.columns:
            continue
        values = df[col]
        out_of_range = values.notna() & ((values < low) | (values > high))
        invalid |= out_of_range
    if {"sysBP", "diaBP"} <= set(df.columns):
        invalid |= df["diaBP"] >= df["sysBP"]
    return invalid


# Cleaning
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of the Framingham data with no missing values.

    1. Drop exact duplicate rows.
    2. Drop rows with implausible values
    3. cigsPerDay: non-smokers with a missing value get 0; smokers get the
       median among smokers (so non-smokers do not pull the median to zero).
    4. Every other numeric column: median imputation.
    5. Binary and ordinal columns are cast back to integers.

    A summary of what was done is stored in result.attrs["cleaning_report"].

    Raises:
    DataValidationError
        If required columns are missing or no rows survive cleaning.
    """
    validate_columns(df)
    out = df.copy()
    report: dict[str, int | dict[str, int]] = {"rows_in": len(out)}

    # duplicates
    n_before = len(out)
    out = out.drop_duplicates()
    report["duplicates_removed"] = n_before - len(out)

    # implausible values
    invalid = find_invalid_rows(out)
    report["invalid_rows_removed"] = int(invalid.sum())
    out = out.loc[~invalid].copy()
    if out.empty:
        raise DataValidationError("No rows remain after removing invalid values.")

    report["values_imputed"] = {col: int(n) for col, n in out.isna().sum().items() if n > 0}

    # smoking-aware imputation of cigsPerDay
    if out["cigsPerDay"].isna().any():
        smoker = out["currentSmoker"] == 1
        smoker_median = out.loc[smoker, "cigsPerDay"].median()
        out.loc[~smoker & out["cigsPerDay"].isna(), "cigsPerDay"] = 0
        out.loc[smoker & out["cigsPerDay"].isna(), "cigsPerDay"] = smoker_median

    # median imputation for everything else
    for col in numeric_columns(out):
        if out[col].isna().any():
            out[col] = out[col].fillna(out[col].median())

    # restore integer types for categorical codes
    for col in (*BINARY_COLUMNS, "education"):
        out[col] = out[col].round().astype(int)

    out = out.reset_index(drop=True)
    report["rows_out"] = len(out)
    out.attrs["cleaning_report"] = report
    return out


def numeric_columns(df: pd.DataFrame) -> list[str]:
    """List the numeric columns of df"""
    return [col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])]


def save_clean_data(df: pd.DataFrame,
                    path = f"{OUTPUT_PATH}/framingham_clean.csv"):
    """Write df to CSV and return the path."""
    df.to_csv(path, index=False, lineterminator="\n")
    return path


if __name__ == "__main__":
    raw = load_data()
    print(f"Loaded {len(raw):,} rows x {raw.shape[1]} columns from {DATASET_PATH}")
    print("\nMissing values:\n", missing_value_report(raw), sep="")
    clean = clean_data(raw)
    print("\nCleaning report:", clean.attrs["cleaning_report"])
    print("Remaining NaNs:", int(clean.isna().sum().sum()))
    print("Saved to", save_clean_data(clean))
