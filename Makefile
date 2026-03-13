.PHONY: install train train-xgb train-rf train-lr train-tuned train-custom \
       serve serve-mlflow mlflow-ui clean test lint

# ── Setup ─────────────────────────────────────────────────────────────
install:
	pip install -r requirements.txt

# ── Training ──────────────────────────────────────────────────────────
train:                             ## Train with default config (LightGBM)
	python -m src.models.train

train-xgb:                         ## Train with XGBoost
	python -m src.models.train model=xgboost

train-rf:                          ## Train with Random Forest
	python -m src.models.train model=random_forest

train-lr:                          ## Train with Logistic Regression
	python -m src.models.train model=logistic

train-tuned:                       ## Train default model with Optuna tuning
	python -m src.models.train model.optuna.enabled=true

train-no-tune:                     ## Train default model without tuning
	python -m src.models.train model.optuna.enabled=false

train-custom:                      ## Train with custom args: make train-custom ARGS="model=xgboost model.optuna.n_trials=100"
	python -m src.models.train $(ARGS)

# ── Serving ───────────────────────────────────────────────────────────
serve:                             ## Serve API from joblib artifact
	MODEL_SOURCE=joblib uvicorn src.serving.app:app --reload --port 8000

serve-mlflow:                      ## Serve API from MLflow registry
	MODEL_SOURCE=mlflow uvicorn src.serving.app:app --reload --port 8000

# ── Experiment Tracking ───────────────────────────────────────────────
mlflow-ui:                         ## Open MLflow dashboard at :5000
	mlflow ui --backend-store-uri mlruns --port 5000

# ── Quality ───────────────────────────────────────────────────────────
lint:                              ## Run ruff linter
	ruff check src/

test:                              ## Run tests
	python -m pytest tests/ -v

# ── Cleanup ───────────────────────────────────────────────────────────
clean:                             ## Remove generated artifacts
	rm -rf outputs/ mlruns/ models/plots/ models/artifacts/ __pycache__
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true

# ── Help ──────────────────────────────────────────────────────────────
help:                              ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'
