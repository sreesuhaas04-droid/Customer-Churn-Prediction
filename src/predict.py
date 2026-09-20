"""Score customers with the trained churn model.

Usage:
    python -m src.predict --customer "tenure=3,monthly_charges=95,contract=Month-to-month,support_calls=6"
    python -m src.predict --csv customers.csv --output scored.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from . import CATEGORICAL_FEATURES, NUMERIC_FEATURES

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


def load_model():
    return joblib.load(ARTIFACTS / "churn_model.joblib")


def risk_tier(p: float) -> str:
    if p >= 0.6:
        return "High"
    if p >= 0.3:
        return "Medium"
    return "Low"


def _with_engineered(row: dict) -> dict:
    """Compute engineered features for a single raw customer dict."""
    tenure = max(float(row.get("tenure_months", 12) or 12), 1)
    monthly = float(row.get("monthly_charges", 0) or 0)
    row = dict(row)
    row.setdefault("services_count", 0)
    row.setdefault("charge_per_tenure", monthly / tenure)
    row["tenure_bucket"] = (
        "0-6m" if tenure <= 6 else "6-12m" if tenure <= 12
        else "12-24m" if tenure <= 24 else "24-48m" if tenure <= 48 else "48m+"
    )
    return row


def score_customer(model, row: dict) -> dict:
    row = _with_engineered(row)
    import pandas as pd

    frame = pd.DataFrame([row])
    proba = float(model.predict_proba(frame)[0, 1])
    return {"churn_probability": round(proba, 4), "risk_tier": risk_tier(proba)}


def _parse_customer(spec: str) -> dict:
    row: dict = {}
    for pair in spec.split(","):
        k, v = pair.split("=", 1)
        k, v = k.strip(), v.strip()
        if k in CATEGORICAL_FEATURES or k in ("contract", "payment_method", "internet_service"):
            row[k] = v
        else:
            row[k] = float(v)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Score customers for churn risk")
    parser.add_argument("--customer", type=str, help="key=value pairs, comma-separated")
    parser.add_argument("--csv", type=Path, help="batch CSV of customers")
    parser.add_argument("--output", type=Path, default=Path("scored.csv"))
    args = parser.parse_args()

    model = load_model()
    if args.customer:
        row = _parse_customer(args.customer)
        result = score_customer(model, row)
        print(f"Churn probability : {result['churn_probability']:.1%}")
        print(f"Risk tier         : {result['risk_tier']}")
    elif args.csv:
        df = pd.read_csv(args.csv)
        scored = df.copy()
        probs = []
        for _, r in df.iterrows():
            probs.append(score_customer(model, r.to_dict())["churn_probability"])
        scored["churn_probability"] = probs
        scored["risk_tier"] = [risk_tier(p) for p in probs]
        scored.to_csv(args.output, index=False)
        print(f"Scored {len(scored)} customers -> {args.output}")
        print(scored["risk_tier"].value_counts().to_string())
    else:
        parser.error("provide --customer or --csv")


if __name__ == "__main__":
    main()
