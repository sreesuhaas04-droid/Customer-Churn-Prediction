"""Tests for the churn pipeline: generation, cleaning, engineering, model, scoring."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.generate_dataset import generate  # noqa: E402
from src.preprocess import clean, preprocess  # noqa: E402


def test_generation_shape_and_rate():
    df = generate(n=1500)
    assert len(df) == 1500
    assert df["churn"].isin([0, 1]).all()
    assert 0.1 < df["churn"].mean() < 0.6


def test_clean_repairs_injected_dirt():
    df = generate(n=800)
    cleaned = clean(df)
    assert cleaned["total_charges"].isnull().sum() == 0
    assert (cleaned["support_calls"] >= 0).all()
    cap = cleaned["monthly_charges"].median() * 5
    assert (cleaned["monthly_charges"] <= cap).all()


def test_engineered_features():
    from src.features import add_engineered_features

    df = add_engineered_features(clean(generate(n=500)))
    assert {"tenure_bucket", "services_count", "charge_per_tenure"} <= set(df.columns)
    assert df["services_count"].between(0, 3).all()


def test_preprocess_shapes():
    from src import CATEGORICAL_FEATURES, NUMERIC_FEATURES

    df = generate(n=1200)
    split = preprocess(df)
    assert split.X_train.shape[0] == int(0.8 * len(df))
    assert split.X_train.shape[1] == len(NUMERIC_FEATURES + CATEGORICAL_FEATURES)


def test_train_small_model_and_score():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    df = generate(n=1000)
    split = preprocess(df)
    model = Pipeline([("prep", split.preprocessor), ("model", LogisticRegression(max_iter=1000))])
    model.fit(split.X_train, split.y_train)
    assert hasattr(model, "predict_proba")

    from src.predict import score_customer

    row = {
        "age": 45, "tenure_months": 3, "monthly_charges": 95.0, "total_charges": 285.0,
        "contract": "Month-to-month", "payment_method": "Electronic check",
        "internet_service": "Fiber optic", "support_calls": 6,
        "online_security": 0, "paperless_billing": 1,
    }
    result = score_customer(model, row)
    assert 0.0 <= result["churn_probability"] <= 1.0
    assert result["risk_tier"] in {"Low", "Medium", "High"}
