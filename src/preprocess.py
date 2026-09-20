"""Cleaning + preprocessing pipeline for churn data."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET

RANDOM_STATE = 42


@dataclass
class PreprocessResult:
    """Raw stratified splits plus a preprocessor fitted on the training half."""

    preprocessor: ColumnTransformer
    X_train: pd.DataFrame  # raw (untransformed) training features
    X_test: pd.DataFrame  # raw (untransformed) test features
    y_train: pd.Series
    y_test: pd.Series
    feature_names: list[str]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix injected dirt: missing totals, negative calls, 10x charge outliers."""
    out = df.copy()
    out["total_charges"] = pd.to_numeric(out["total_charges"], errors="coerce")
    out["total_charges"] = out["total_charges"].fillna(
        out["monthly_charges"] * out["tenure_months"]
    )
    out.loc[out["support_calls"] < 0, "support_calls"] = 0
    # Extreme charges (10x injections): cap at 5x the median, a stable threshold.
    cap = out["monthly_charges"].median() * 5
    out.loc[out["monthly_charges"] > cap, "monthly_charges"] = cap
    return out


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def preprocess(df: pd.DataFrame, test_size: float = 0.2) -> PreprocessResult:
    from .features import add_engineered_features

    data = add_engineered_features(clean(df))
    X = data[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = data[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )

    pre = build_preprocessor().fit(X_train)

    return PreprocessResult(
        preprocessor=pre,
        X_train=X_train.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_train=y_train.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
        feature_names=pre.get_feature_names_out().tolist(),
    )
