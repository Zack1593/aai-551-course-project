
"""
Evaluation.py
Author: Group 15: likith Kanumuri
Date: 2026-11
Model Evaluation section to evaluate how accurately your Logistic Regression model predicts whether a person will develop coronary heart disease (CHD).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

from data_loader import (
    load_data,
    clean_data,
    PREDICTORS,
    TARGET,
    OUTPUT_PATH
)


def evaluate_model():

    # 1. Load and clean dataset
    df = clean_data(load_data())

    X = df[list(PREDICTORS)]
    y = df[TARGET]

    # 2. Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # 3. Build Logistic Regression pipeline
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("logistic", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ))
    ])

    # 4. Train model
    model.fit(X_train, y_train)

    # 5. Generate predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # 6. Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_prob)

    print("\n========== MODEL EVALUATION ==========")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC-AUC:   {auc:.4f}")

    # 7. Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    print("\nConfusion Matrix:")
    print(cm)

    # 8. Classification report
    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["No CHD", "CHD"],
        zero_division=0
    ))

    # 9. Save evaluation figures
    output_dir = Path(OUTPUT_PATH) / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Confusion matrix plot
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No CHD", "CHD"]
    ).plot(ax=ax, cmap="Blues", values_format="d")

    ax.set_title("Logistic Regression - Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # ROC curve
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(
        y_test,
        y_prob,
        name=f"Logistic Regression (AUC = {auc:.3f})",
        ax=ax
    )

    ax.plot([0, 1], [0, 1], "k--", label="Random Classifier")
    ax.set_title("ROC Curve - 10-Year CHD Prediction")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "roc_curve_evaluation.png", dpi=150)
    plt.close(fig)

    # 10. Save metrics to CSV
    results = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC"
        ],
        "Score": [
            accuracy,
            precision,
            recall,
            f1,
            auc
        ]
    })

    results.to_csv(
        Path(OUTPUT_PATH) / "model_evaluation.csv",
        index=False
    )

    print("\nEvaluation results saved successfully!")
    print(f"Figures: {output_dir}")
    print(f"Metrics: {Path(OUTPUT_PATH) / 'model_evaluation.csv'}")

    return model, results


if __name__ == "__main__":
    evaluate_model()
