"""Benchmark churn classifiers, train the best, and export evaluation reports.

Usage:
    python -m src.train [--csv data/telco_churn.csv]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

from .preprocess import preprocess

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"

MODELS = {
    "logistic_regression": lambda: LogisticRegression(max_iter=2000, class_weight="balanced"),
    "random_forest": lambda: RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42),
    "gradient_boosting": lambda: GradientBoostingClassifier(random_state=42),
}


def train(csv_path: Path = ROOT / "data" / "telco_churn.csv") -> dict:
    sns.set_theme(style="whitegrid")
    df = pd.read_csv(csv_path)
    split = preprocess(df)

    # 3-model benchmark with stratified 5-fold CV on ROC AUC.
    cv_results = {}
    for name, factory in MODELS.items():
        pipe = Pipeline([("prep", split.preprocessor), ("model", factory())])
        scores = cross_val_score(pipe, split.X_train, split.y_train, cv=5, scoring="roc_auc")
        cv_results[name] = scores
        print(f"{name:<20} ROC AUC: {scores.mean():.4f} ± {scores.std():.4f}")

    best_name = max(cv_results, key=lambda k: cv_results[k].mean())
    print(f"\nSelected model: {best_name}")

    model = Pipeline([("prep", split.preprocessor), ("model", MODELS[best_name]())])
    model.fit(split.X_train, split.y_train)

    proba = model.predict_proba(split.X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    auc = roc_auc_score(split.y_test, proba)

    ARTIFACTS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    joblib.dump(model, ARTIFACTS / "churn_model.joblib")
    joblib.dump(best_name, ARTIFACTS / "model_name.joblib")

    metrics = {
        "best_model": best_name,
        "test_roc_auc": round(auc, 4),
        "test_f1": round(f1_score(split.y_test, pred), 4),
        "cv_roc_auc": {
            k: {"mean": round(v.mean(), 4), "std": round(v.std(), 4)}
            for k, v in cv_results.items()
        },
        "classification_report": classification_report(split.y_test, pred, output_dict=True),
    }
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    _plot_roc(split.y_test, proba, auc)
    _plot_pr(split.y_test, proba)
    _plot_confusion(split.y_test, pred)
    _plot_cv_box(cv_results)

    print(f"Test ROC AUC: {auc:.4f}  ->  {REPORTS/'metrics.json'}")
    return metrics


def _plot_roc(y_true, proba, auc: float) -> None:
    fpr, tpr, _ = roc_curve(y_true, proba)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS / "roc_curve.png", dpi=150)
    plt.close(fig)


def _plot_pr(y_true, proba) -> None:
    precision, recall, _ = precision_recall_curve(y_true, proba)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, lw=2, color="darkorange")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall Curve")
    fig.tight_layout()
    fig.savefig(REPORTS / "precision_recall.png", dpi=150)
    plt.close(fig)


def _plot_confusion(y_true, pred) -> None:
    cm = confusion_matrix(y_true, pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Retained", "Churned"], yticklabels=["Retained", "Churned"])
    ax.set(xlabel="Predicted", ylabel="Actual", title="Confusion Matrix")
    fig.tight_layout()
    fig.savefig(REPORTS / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def _plot_cv_box(cv_results: dict) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.boxplot(cv_results.values())
    ax.set_xticklabels(cv_results.keys())
    ax.set(ylabel="ROC AUC", title="5-Fold CV Model Comparison")
    fig.tight_layout()
    fig.savefig(REPORTS / "model_comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=ROOT / "data" / "telco_churn.csv")
    args = parser.parse_args()
    train(args.csv)
