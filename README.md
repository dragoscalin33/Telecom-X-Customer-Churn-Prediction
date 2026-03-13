# TelecomX Churn Prediction — Production ML Pipeline (v1.0)

> **Recall > 85%** | LightGBM + Optuna + SHAP | FastAPI + MLflow | Hydra Config

A production-grade machine learning system that predicts customer churn for a telecom company, enabling proactive retention strategies. Built with a modular architecture, automated hyperparameter tuning, experiment tracking, and a real-time prediction API.

---

## Pipeline Overview

<p align="center">
  <a href="https://htmlpreview.github.io/?https://github.com/dragoscalin33/Telecom-X-Customer-Churn-Prediction/blob/main/docs/pipeline_overview.html">
    <img src="https://img.shields.io/badge/%F0%9F%94%8D_View_Interactive-Pipeline_Diagram-blueviolet?style=for-the-badge" alt="View Pipeline Diagram">
  </a>
</p>

---

## Architectural Evolution

| Aspect | v0 (Notebook) | v1 (Production) |
|:---|:---|:---|
| **Configuration** | Hardcoded in cells | YAML via Hydra (zero magic numbers) |
| **Experiments** | `print()` to stdout | MLflow tracking + Model Registry |
| **Validation** | None | Pandera schemas + fallback assertions |
| **Cross-Validation** | Single 80/20 split | Stratified K-Fold (5-fold) |
| **Models** | LR + RF (no tuning) | LightGBM / XGBoost / RF / LR + Optuna |
| **Explainability** | Feature importance only | SHAP + feature importance + threshold analysis |
| **Serving** | None | FastAPI with `/predict`, `/predict/batch`, `/health` |
| **Reproducibility** | Difficult | Full config + MLflow + seed management |

---

## Project Structure

```
telecomx-churn-prod/
├── config/                        # Hydra YAML configs (single source of truth)
│   ├── config.yaml               # Main config composing all groups
│   ├── model/                    # lgbm.yaml, xgboost.yaml, random_forest.yaml, logistic.yaml
│   ├── data/                     # telecom_v1.yaml
│   ├── features/                 # full.yaml
│   └── threshold/                # retention_first.yaml
├── src/                           # Production Python modules
│   ├── data/                     # preprocess.py, validate.py
│   ├── features/                 # engineer.py
│   ├── models/                   # train.py, evaluate.py, export.py
│   ├── serving/                  # app.py (FastAPI)
│   └── utils/                    # metrics.py
├── data/                          # Data directory (git-ignored)
│   ├── raw/                      # Original CSV
│   └── processed/                # Cleaned/engineered data
├── models/                        # Model artifacts (git-ignored)
│   ├── artifacts/                # Joblib exports
│   └── plots/                    # Confusion matrix, SHAP, feature importance
├── notebooks/                     # Interactive documentation
├── docs/                          # Additional documentation
├── Makefile                       # Convenience commands
├── requirements.txt               # Dependencies
└── .gitignore
```

---

## Training Pipeline (11 Steps)

```
1. Load raw CSV                          (src/data/preprocess.py)
2. Clean & type-coerce                   (src/data/preprocess.py)
3. Feature engineering (8 derived)       (src/features/engineer.py)
4. Feature selection                     (src/features/engineer.py)
5. Schema validation (Pandera)           (src/data/validate.py)
6. Stratified train/test split (80/20)   (src/models/train.py)
7. [Optional] Optuna HP search           (src/models/train.py)
8. Stratified 5-Fold CV on train set     (src/models/evaluate.py)
9. Train final model + holdout eval      (src/models/train.py)
10. Threshold optimisation (F2-score)    (src/models/evaluate.py)
11. Export artifact + MLflow registry    (src/models/export.py)
```

---

## Quick Start

```bash
# 1. Install dependencies
make install

# 2. Train with defaults (LightGBM + Optuna)
make train

# 3. Train with XGBoost
make train-xgb

# 4. Train without tuning (faster)
make train-no-tune

# 5. Custom training
make train-custom ARGS="model=xgboost model.optuna.n_trials=100"

# 6. View experiments
make mlflow-ui    # → http://localhost:5000

# 7. Serve API
make serve        # → http://localhost:8000

# 8. Test prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "internet_service": "Fiber optic",
    "contract": "Month-to-month",
    "payment_method": "Electronic check",
    "tenure": 3,
    "monthly_charges": 85.0,
    "total_charges": 255.0,
    "paperless_billing": 1
  }'
```

---

## Key Technical Decisions

### Why LightGBM as default (not Random Forest)?

The original notebook used Random Forest with 99.8% train accuracy vs 84% test accuracy — a clear sign of overfitting. LightGBM with proper regularisation (via Optuna) achieves better generalisation while being significantly faster to train.

### Why Optuna for hyperparameter tuning?

Instead of manual tuning or grid search, Optuna uses Bayesian optimisation (TPE sampler) to efficiently explore the hyperparameter space. With 50 trials it typically finds configurations that outperform manual tuning by 2-5% on F1.

### Why threshold 0.40 (not 0.50)?

The cost of losing a customer (LTV loss + acquisition cost of replacement) is much higher than a false positive (offering a retention discount to someone who would have stayed). The F2-score search with beta=2 doubles the weight on Recall, and the business override at 0.40 ensures we catch 85%+ of at-risk customers.

### Why SHAP explanations?

Feature importance from tree models shows *what* features matter but not *how* they affect individual predictions. SHAP values provide per-customer explanations, enabling the retention team to personalise their outreach.

### Why no SMOTE in production?

The original notebook used SMOTE (oversampling). In production, we use `class_weight='balanced'` in the model instead, which adjusts the loss function without creating synthetic samples. This avoids the risk of training on artificial data and is more robust.

---

## API Reference

### `GET /health`

Returns model status, version, threshold, and feature count.

### `POST /predict`

Score a single customer for churn risk.

**Response:**
```json
{
  "prediction": "HIGH_RISK",
  "probability": 0.7823,
  "risk_color": "red",
  "recommended_action": "Urgent retention offer",
  "model_version": "lgbm",
  "customer_profile": {
    "tenure": 3,
    "contract": "Month-to-month",
    "monthly_charges": 85.0,
    "total_services": 2
  }
}
```

### Risk Semaphore

| Probability | Label | Color | Action |
|:---|:---|:---|:---|
| < 0.30 | LOW_RISK | Green | Standard engagement |
| 0.30 – 0.60 | MEDIUM_RISK | Yellow | Proactive outreach |
| > 0.60 | HIGH_RISK | Red | Urgent retention offer |

### `POST /predict/batch`

Score multiple customers in a single request.

---

## Technology Stack

| Category | Tools |
|:---|:---|
| **ML** | LightGBM, XGBoost, scikit-learn |
| **Tuning** | Optuna (Bayesian, TPE sampler) |
| **Explainability** | SHAP |
| **Config** | Hydra + OmegaConf |
| **Tracking** | MLflow (experiments + Model Registry) |
| **Validation** | Pandera |
| **API** | FastAPI + Uvicorn + Pydantic |
| **Serialisation** | Joblib |
| **Visualisation** | Matplotlib, Seaborn |

---

## Dataset

- **Source:** TelecomX customer database (7,043 customers)
- **Target:** Binary churn (1 = churned, 0 = stayed)
- **Class balance:** ~73% stayed / ~27% churned
- **Features:** 23 raw columns + 8 engineered = 31 total
- **Engineered features:** tenure_group, avg_monthly_charge, total_services, has_premium_support, has_streaming_bundle, charge_per_service, is_new_customer, gender_encoded

---

**Author:** [Dragos Calin](https://www.linkedin.com/in/dragos-calin33/)
**Repository:** [GitHub](https://github.com/DragosCalin/TelecomX_Churn_Production)
