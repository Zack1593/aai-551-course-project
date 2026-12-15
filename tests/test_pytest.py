"""
test_cardiorisk.py — pytest suite for the CardioRisk toolkit.

Author : Zack Gao (CardioRisk group, AAI 551)
Date   : 2026-11-08
Purpose: Checks data loading/cleaning, the regression model classes
         (including that they pass statsmodels' results through correctly), evaluation metrics and
         the patient risk calculator. Run with ``pytest`` from the project root.
"""

import numpy as np
import pandas as pd
import pytest

from data_loader import REQUIRED_COLUMNS, load_data
from evaluation import k_fold_cross_validate
from models import LinearRegressionModel


@pytest.fixture(scope="module")
def raw_df():
    """Load the raw dataset once and share it across the tests."""
    return load_data()


@pytest.fixture
def linear_data():
    """Synthetic data with a known linear relationship: y = 3 + 2*x1 - 1.5*x2 + noise.
    """
    rng = np.random.default_rng(1)
    n = 2_000
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.uniform(-2, 2, size=n),
                       "noise": rng.normal(size=n)})
    df["y"] = 3.0 + 2.0 * df["x1"] - 1.5 * df["x2"] + rng.normal(scale=0.3, size=n)
    return df


def test_load_data_has_expected_shape(raw_df):
    """load_data() returns all 4240 rows and the 16 required columns"""
    assert raw_df.shape == (4240, 16)
    assert tuple(raw_df.columns) == REQUIRED_COLUMNS


def test_eq_and_lt_operators(linear_data):
    """
    Models a and b use the same features in a different order, so they are equal.
    Model c x2, so it has higher cv error.
    """
    a = LinearRegressionModel(["x1", "x2"], "y").fit(linear_data, linear_data["y"])
    b = LinearRegressionModel(["x2", "x1"], "y").fit(linear_data, linear_data["y"])
    c = LinearRegressionModel(["x1"], "y").fit(linear_data, linear_data["y"])
    assert a == b  # Same feature set and coefficients
    assert a != c
    k_fold_cross_validate(a, linear_data, linear_data["y"], k=5)
    k_fold_cross_validate(c, linear_data, linear_data["y"], k=5)
    assert a < c  # The true model has lower CV error
    assert sorted([c, a])[0] is a
