"""
models.py - linear and logistic regression models.

Author: Group 15
Date: 2026-12
Description:
    statsmodels fits the models and computes the statistics
    summary(): standard errors, test statistics, p-values and AIC.
    The classes here give both models the same simple interface.
    The module also has VIF and two AIC feature selection functions
    (stepwise and recursive backward elimination).
"""

import math

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

# ================================ Helpers
def sigmoid(z):
    """Logistic function 1 / (1 + e^-z), kept strictly between 0 and 1."""
    z = np.clip(np.asarray(z, dtype=float), -500, 500)   # avoid overflow in exp
    p = 1.0 / (1.0 + np.exp(-z))
    return np.clip(p, 1e-15, 1 - 1e-15)


def significance_stars(p):
    """Return the R-style significance code for a p-value."""
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    elif p < 0.1:
        return "."
    else:
        return ""


class NotFittedError(RuntimeError):
    """Raised when a model is used before fit() is called."""


