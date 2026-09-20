"""Feature engineering for churn prediction."""
from __future__ import annotations

import pandas as pd


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add tenure buckets, service counts, and charge-per-tenure ratio."""
    out = df.copy()

    out["tenure_bucket"] = pd.cut(
        out["tenure_months"], bins=[0, 6, 12, 24, 48, 200],
        labels=["0-6m", "6-12m", "12-24m", "24-48m", "48m+"],
    ).astype(str)

    out["services_count"] = (
        out["internet_service"].ne("No").astype(int)
        + out["online_security"].astype(int)
        + out["paperless_billing"].astype(int)
    )

    out["charge_per_tenure"] = (
        out["monthly_charges"] / out["tenure_months"].clip(lower=1)
    ).round(3)
    return out
