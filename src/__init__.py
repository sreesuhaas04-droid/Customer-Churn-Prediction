"""Customer Churn Prediction package."""
__version__ = "1.0.0"

NUMERIC_FEATURES = [
    "age", "tenure_months", "monthly_charges", "total_charges",
    "support_calls", "online_security", "paperless_billing",
    "services_count", "charge_per_tenure",
]
CATEGORICAL_FEATURES = ["contract", "payment_method", "internet_service", "tenure_bucket"]
TARGET = "churn"
