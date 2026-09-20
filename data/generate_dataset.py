"""Generate a realistic telecom churn dataset with interpretable churn drivers.

Churn probability follows a logistic model over customer attributes, so the
data exhibits the classic telecom churn signals: new customers churn more,
month-to-month contracts churn more, support calls increase risk, and
auto-pay/online-security reduce it.

Usage:
    python data/generate_dataset.py    # writes data/telco_churn.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RANDOM_SEED = 42
N_CUSTOMERS = 7000

CATEGORICAL = {
    "contract": ["Month-to-month", "One year", "Two year"],
    "payment_method": ["Credit card", "Bank transfer", "Electronic check", "Mailed check"],
    "internet_service": ["Fiber optic", "DSL", "No"],
}

FEATURES = [
    "age", "tenure_months", "monthly_charges", "total_charges",
    "contract", "payment_method", "internet_service",
    "support_calls", "online_security", "paperless_billing",
]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def generate(n: int = N_CUSTOMERS, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    size = n

    age = np.clip(rng.normal(42, 15, size), 18, 85).round()
    tenure = np.clip(rng.exponential(30, size), 1, 96).round()
    contract = rng.choice(CATEGORICAL["contract"], size, p=[0.5, 0.27, 0.23])
    payment = rng.choice(CATEGORICAL["payment_method"], size, p=[0.28, 0.26, 0.32, 0.14])
    internet = rng.choice(CATEGORICAL["internet_service"], size, p=[0.44, 0.36, 0.20])
    support_calls = rng.poisson(1.3, size)
    online_security = rng.binomial(1, 0.35, size)
    paperless = rng.binomial(1, 0.6, size)

    base = 22 + rng.gamma(4.0, 14.0, size)
    internet_premium = np.where(internet == "Fiber optic", 25, np.where(internet == "DSL", 10, 0))
    monthly = np.clip(base + internet_premium + rng.normal(0, 6, size), 18, 135).round(2)
    total = (monthly * tenure * rng.uniform(0.97, 1.0, size)).round(2)

    logit = (
        -1.4
        - 0.075 * tenure
        + 0.50 * support_calls
        + 0.018 * monthly
        - 2.00 * (contract == "Two year")
        - 0.80 * (contract == "One year")
        + 0.70 * (payment == "Electronic check")
        - 1.00 * online_security
        + 0.35 * paperless
        + 0.70 * (internet == "Fiber optic")
    )
    churn = rng.binomial(1, _sigmoid(logit))

    df = pd.DataFrame(
        {
            "customer_id": [f"C{i:05d}" for i in range(size)],
            "age": age,
            "tenure_months": tenure,
            "monthly_charges": monthly,
            "total_charges": total,
            "contract": contract,
            "payment_method": payment,
            "internet_service": internet,
            "support_calls": support_calls,
            "online_security": online_security,
            "paperless_billing": paperless,
            "churn": churn,
        }
    )
    # Inject a small amount of realistic data dirt for the cleaning step to fix.
    dirty = rng.choice(size, size=25, replace=False)
    df.loc[dirty[:10], "total_charges"] = np.nan
    df.loc[dirty[10:20], "support_calls"] = -1
    df.loc[dirty[20:], "monthly_charges"] = df.loc[dirty[20:], "monthly_charges"] * 10
    return df


def main() -> None:
    out = Path(__file__).with_name("telco_churn.csv")
    df = generate()
    out.write_text(df.to_csv(index=False))
    print(f"Wrote {len(df)} rows -> {out}")
    print(f"Churn rate: {df['churn'].mean():.1%}")


if __name__ == "__main__":
    main()
