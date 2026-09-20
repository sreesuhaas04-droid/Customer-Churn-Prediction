# 📉 Customer Churn Prediction

A production-style churn classification pipeline: synthetic telecom data with realistic churn drivers, feature engineering, model comparison (Logistic Regression, Random Forest, Gradient Boosting), evaluation with ROC/pr curves, and a business-insights report translating predictions into revenue at risk.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-GradientBoosting-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

## ✨ Features

- **Realistic synthetic telecom dataset** (~7,000 customers) with interpretable churn drivers — tenure, contract type, support calls, monthly charges, payment method
- **Feature engineering** — tenure buckets, `services_count`, `charge_per_tenure`, auto-renew flags
- **Three-model benchmark** — Logistic Regression vs Random Forest vs Gradient Boosting, compared with stratified 5-fold CV; best model auto-selected by ROC AUC
- **Full evaluation suite** — ROC curve, precision-recall curve, confusion matrix, classification report (all exported to `reports/`)
- **Actionable business insights** — churn rate by segment, monthly revenue at risk, top churn drivers, retention playbook targets (`reports/insights.md`)
- **Batch scoring** — score a CSV of customers and export risk tiers (High/Medium/Low)

## 🏗️ Pipeline

```
data/generate_dataset.py → data/telco_churn.csv
        │
src/features.py  ─ engineered features (tenure buckets, service counts)
src/preprocess.py─ cleaning + one-hot encoding via ColumnTransformer
        │
src/train.py     ─ 3-model benchmark → artifacts/churn_model.joblib
        │           reports/metrics.json · roc_curve.png · confusion_matrix.png
        ▼
src/insights.py  ─ reports/insights.md (segments, revenue at risk, drivers)
src/predict.py   ─ CLI + batch CSV scoring with risk tiers
```

## 🚀 Quickstart

```bash
pip install -r requirements.txt

python data/generate_dataset.py        # create dataset
python -m src.train                    # benchmark, train best model, export reports
python -m src.insights                 # business insights report
python -m src.predict --customer "age=45,tenure=3,monthly_charges=95,contract=Month-to-month,support_calls=6"
```

### Batch scoring

```bash
python -m src.predict --csv customers.csv --output scored.csv
```

`customers.csv` must contain the raw feature columns (same names as the dataset, minus `churn`). Output adds `churn_probability` and `risk_tier` (High ≥ 0.6, Medium ≥ 0.3, Low below).

## 📊 Results (default seed)

| Model | ROC AUC (5-fold CV) |
|---|---|
| Logistic Regression | ~0.87 |
| Gradient Boosting | ~0.86 |
| Random Forest | ~0.85 |

Held-out test ROC AUC ≈ **0.88**. The logistic model wins because the underlying
churn process is additive in log-odds — a good reminder that fancier models are
not always better.

Top churn drivers (permutation importance): tenure, support calls, monthly charges, contract type.

## 🧪 Tests

```bash
pytest -q
```

## 📁 Structure

```
├── data/generate_dataset.py
├── src/{features,preprocess,train,insights,predict}.py
├── tests/test_churn.py
├── artifacts/   reports/   (generated)
└── requirements.txt
```

## 📄 License

MIT — see [LICENSE](LICENSE).
