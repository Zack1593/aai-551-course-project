"""
Evaluation.py
Author: Group 15: likith Kanumuri, Zack Gao
Date: 2026-12
Purpose: Model-evaluation:
        k-fold cross-validation,
        RMSE / R-squared for linear models,
        accuracy / sensitivity for logistic models,
        CSV export of model results.
"""

import math
import numpy as np
import pandas as pd

from data_loader import PREDICTORS, TARGET, clean_data, load_data
from models import LogisticRegressionModel


# Fold generation
def kfold_indices(n, k=10, shuffle=True, seed=42):
    """(train_idx, test_idx) k-fold cross-validation.

    Generator: each fold is produced only when the caller asks for it.
    Fold sizes differ by at most one.
    """
    if not 2 <= k <= n:
        raise ValueError(f"k must be between 2 and n ({n}); got {k}.")
    idx = np.random.default_rng(seed).permutation(n) if shuffle else np.arange(n)
    fold_sizes = np.full(k, n // k)
    fold_sizes[: n % k] += 1
    start = 0
    for size in fold_sizes:
        test = idx[start:start + size]
        train = np.concatenate([idx[:start], idx[start + size:]])
        yield train, test
        start += size


# For Linear Regression
def regression_metrics(y_true, y_pred):
    """Return RMSE and R-squared"""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    resid = y_true - y_pred
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    return {
        "RMSE": math.sqrt(float(np.mean(resid ** 2))),
        "R-squared": 1 - float(resid @ resid) / ss_tot if ss_tot > 0 else float("nan"),
    }


# Confusion matrix
def confusion_matrix(y_true, y_pred):
    """Confusion matrix as a dict.

    Raises:
    TypeError
        If y_true or y_pred cannot be converted to integer labels.
    ValueError
        If y_true and y_pred have different lengths.
    """
    try:
        y_true = np.asarray(y_true).astype(int)
        y_pred = np.asarray(y_pred).astype(int)
    except (ValueError, TypeError) as exc:
        # Counting with non-numeric labels would give wrong results
        raise TypeError("y_true and y_pred must contain numeric 0/1 labels.") from exc
    if y_true.shape != y_pred.shape:
        raise ValueError(f"y_true and y_pred differ in length")
    return {
        "tn": int(np.sum((y_true == 0) & (y_pred == 0))),
        "fp": int(np.sum((y_true == 0) & (y_pred == 1))),
        "fn": int(np.sum((y_true == 1) & (y_pred == 0))),
        "tp": int(np.sum((y_true == 1) & (y_pred == 1))),
    }


# For Logistic Regression
def classification_metrics(y_true, prob, threshold = 0.5):
    """Accuracy, sensitivity (recall) and precision"""
    y_true = np.asarray(y_true).astype(int)
    prob = np.clip(np.asarray(prob, dtype=float), 1e-15, 1 - 1e-15)
    cm = confusion_matrix(y_true, (prob >= threshold).astype(int))
    total = cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"]

    return {
        "accuracy": (cm["tp"] + cm["tn"]) / total,
        "sensitivity": cm["tp"] / (cm["tp"] + cm["fn"]),  # Recall
        "precision": cm["tp"] / (cm["tp"] + cm["fp"]),
        "log_loss": float(-np.mean(y_true * np.log(prob) + (1 - y_true) * np.log(1 - prob))),

    }


# Cross-validation
def k_fold_cross_validate(model, X, y, k = 10, threshold = 0.5):
    """
    10 fold cross-validation.

    Returns:
    dict: {matricis: {result}}
    """
    y = np.asarray(y, dtype=float)
    X = X.reset_index(drop=True) if isinstance(X, pd.DataFrame) else np.asarray(X)
    folds: list[dict[str, float]] = []

    for fold_no, (train, test) in enumerate(kfold_indices(len(y), k, seed=42), start=1):
        X_train = X.iloc[train]
        X_test = X.iloc[test]
        fold_model = model.clone().fit(X_train, y[train])
        if isinstance(model, LogisticRegressionModel):
            metrics = classification_metrics(y[test], fold_model.predict_proba(X_test), threshold)
        else:
            metrics = regression_metrics(y[test], fold_model.predict(X_test))
        metrics["fold"] = fold_no
        folds.append(metrics)

    frame = pd.DataFrame(folds).set_index("fold")
    result = {"mean": frame.mean().to_dict(), "std": frame.std().to_dict(), "folds": folds}
    model.cv_error = result["mean"]["log_loss" if isinstance(model, LogisticRegressionModel) else "RMSE"]
    return result


# Result formatter
def cv_table(results):
    """Format cross-validation result as a mean +- sd table, one row per model"""
    rows = {}
    for name, res in results.items():
        rows[name] = {m: f"{res['mean'][m]:.4f} +- {res['std'][m]:.4f}" for m in res["mean"]}
    return pd.DataFrame(rows).T

# Save model results
def model_results_frame(models: dict):
    """Stack the coefficient tables of fitted models into one frame."""
    frames = []
    for label, model in models.items():
        table = model.summary().rename(columns={"t_value": "statistic", "z_value": "statistic"})
        table.insert(0, "model", label)
        table["model_type"] = type(model).__name__
        frames.append(table.reset_index())
    return pd.concat(frames, ignore_index=True)


def save_model_results(models, path = "./output/model_results.csv"
                       ):
    """Write the coefficient tables of models to CSV."""
    model_results_frame(models).to_csv(path, index=False, lineterminator="\n")  # LF on every OS
    return path


if __name__ == "__main__":
    df = clean_data(load_data())
    logit = LogisticRegressionModel(list(PREDICTORS), TARGET).fit(df, df[TARGET])
    cv = k_fold_cross_validate(logit, df, df[TARGET], k=10, threshold=0.15)
    print("10-fold CV",
          {m: round(v, 4) for m, v in cv["mean"].items()})
