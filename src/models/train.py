"""
Hydra-managed training pipeline for TelecomX churn prediction.

Supports four engines (LightGBM, XGBoost, Random Forest, Logistic
Regression) with optional Optuna hyperparameter optimisation, Stratified
K-Fold cross-validation, and full MLflow experiment tracking.

Usage
-----
    python -m src.models.train                        # default (LightGBM)
    python -m src.models.train model=xgboost          # XGBoost
    python -m src.models.train model.optuna.enabled=false   # skip tuning
"""

from __future__ import annotations

import logging
import os
import pathlib
from typing import TYPE_CHECKING

import hydra
import mlflow
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.data.preprocess import clean, load_raw
from src.data.validate import validate
from src.features.engineer import build_features, select_features
from src.models.evaluate import (
    log_confusion_matrix,
    log_feature_importance,
    optimize_threshold,
    run_cv,
)
from src.models.export import export_artifact

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


# ── Model factory ─────────────────────────────────────────────────────


def _build_model(
    cfg: DictConfig,
    cat_features: list[str] | None = None,
    all_features: list[str] | None = None,
):
    """Instantiate the model specified in *cfg.model.engine*.

    For LightGBM/XGBoost: returns raw estimator (they handle categoricals natively).
    For RF/Logistic: returns a Pipeline with encoding + scaler.
    """

    engine = cfg.model.engine
    params = OmegaConf.to_container(cfg.model.params, resolve=True)
    cat_features = cat_features or []

    if engine == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(**params)

    if engine == "xgboost":
        from xgboost import XGBClassifier

        params["enable_categorical"] = True
        params["tree_method"] = "hist"
        return XGBClassifier(**params)

    if engine == "random_forest":
        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OrdinalEncoder

        ct = ColumnTransformer(
            [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_features)],
            remainder="passthrough",
        )
        return Pipeline([("encode", ct), ("clf", RandomForestClassifier(**params))])

    if engine == "logistic":
        from sklearn.compose import ColumnTransformer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler

        num_features = [c for c in (all_features or []) if c not in cat_features]
        ct = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features),
            ("num", StandardScaler(), num_features),
        ])
        return Pipeline([("encode", ct), ("clf", LogisticRegression(**params))])

    raise ValueError(f"Unknown model engine: {engine}")


# ── Optuna tuning ─────────────────────────────────────────────────────


def _optuna_tune(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cfg: DictConfig,
    cat_features: list[str],
) -> dict:
    """Run Optuna hyperparameter search and return best params."""

    import optuna
    from sklearn.model_selection import cross_val_score

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    space = OmegaConf.to_container(cfg.model.optuna.search_space, resolve=True)
    engine = cfg.model.engine
    metric = cfg.model.optuna.metric  # "f1"

    def objective(trial: optuna.Trial) -> float:
        params = {}
        for name, bounds in space.items():
            low, high = bounds[0], bounds[1]
            if isinstance(low, int) and isinstance(high, int):
                params[name] = trial.suggest_int(name, low, high)
            elif low > 0:
                params[name] = trial.suggest_float(name, low, high, log=True)
            else:
                params[name] = trial.suggest_float(name, low, high)

        base_params = OmegaConf.to_container(cfg.model.params, resolve=True)
        base_params.update(params)

        if engine == "lightgbm":
            from lightgbm import LGBMClassifier
            model = LGBMClassifier(**base_params)
        elif engine == "xgboost":
            from xgboost import XGBClassifier
            base_params["enable_categorical"] = True
            base_params["tree_method"] = "hist"
            model = XGBClassifier(**base_params)
        elif engine == "random_forest":
            from sklearn.ensemble import RandomForestClassifier
            model = RandomForestClassifier(**base_params)
        elif engine == "logistic":
            from sklearn.linear_model import LogisticRegression
            model = LogisticRegression(**base_params)
        else:
            raise ValueError(f"Unknown engine: {engine}")

        skf = StratifiedKFold(
            n_splits=cfg.cv.n_splits,
            shuffle=cfg.cv.shuffle,
            random_state=cfg.cv.random_state,
        )
        scores = cross_val_score(
            model, X_train, y_train, cv=skf, scoring=metric, n_jobs=-1,
        )
        return scores.mean()

    study = optuna.create_study(direction=cfg.model.optuna.direction)
    study.optimize(
        objective,
        n_trials=cfg.model.optuna.n_trials,
        timeout=cfg.model.optuna.timeout,
        show_progress_bar=True,
    )

    logger.info(
        "Optuna best %s=%.4f (trial %d)",
        metric,
        study.best_value,
        study.best_trial.number,
    )
    return study.best_params


# ── Main entry point ──────────────────────────────────────────────────


@hydra.main(version_base=None, config_path="../../config", config_name="config")
def main(cfg: DictConfig) -> None:
    """End-to-end training pipeline."""

    # Hydra changes cwd — resolve paths relative to original cwd
    orig_cwd = hydra.utils.get_original_cwd()
    os.chdir(orig_cwd)

    logger.info("=" * 60)
    logger.info("TelecomX Churn — Training Pipeline")
    logger.info("Model engine : %s", cfg.model.engine)
    logger.info("Optuna       : %s", cfg.model.optuna.enabled)
    logger.info("=" * 60)

    # ── 1. Load & Clean ──────────────────────────────────────────────
    df_raw = load_raw(cfg)
    df = clean(df_raw, cfg)

    # ── 2. Feature Engineering ───────────────────────────────────────
    df = build_features(df, cfg)
    X, y, feature_names, cat_features = select_features(df, cfg)

    # ── 3. Validate ──────────────────────────────────────────────────
    df_for_val = X.copy()
    df_for_val[cfg.data.target.column] = y
    validate(df_for_val, cfg)

    # ── 4. Train / Test Split ────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=cfg.split.test_size,
        random_state=cfg.split.random_state,
        stratify=y,
    )
    logger.info(
        "Split: train=%d  test=%d  (pos_rate=%.2f%%)",
        len(X_train),
        len(X_test),
        100 * y.mean(),
    )

    # ── 5. MLflow experiment ─────────────────────────────────────────
    tracking_uri = str(pathlib.Path(orig_cwd) / cfg.mlflow.tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)

    run_name = f"{cfg.model.name}_{'tuned' if cfg.model.optuna.enabled else 'default'}"

    with mlflow.start_run(run_name=run_name) as run:
        logger.info("MLflow run: %s", run.info.run_id)

        # Log full config
        flat_cfg = dict(OmegaConf.to_container(cfg, resolve=True))
        mlflow.log_params(_flatten_dict(flat_cfg, max_depth=3))

        # ── 6. Optional Optuna Tuning ────────────────────────────────
        if cfg.model.optuna.enabled:
            logger.info("Running Optuna hyperparameter search …")
            best_params = _optuna_tune(X_train, y_train, cfg, cat_features)
            mlflow.log_params({f"optuna_{k}": v for k, v in best_params.items()})

            # Merge best params into config
            base = OmegaConf.to_container(cfg.model.params, resolve=True)
            base.update(best_params)
            for k, v in best_params.items():
                OmegaConf.update(cfg, f"model.params.{k}", v)

        # ── 7. Cross-Validation ──────────────────────────────────────
        cv_metrics = run_cv(X_train, y_train, cfg, cat_features)
        for k, v in cv_metrics.items():
            mlflow.log_metric(f"cv_{k}", v)

        # ── 8. Train Final Model on Training Set ─────────────────────
        model = _build_model(cfg, cat_features, feature_names)
        model.fit(X_train, y_train)
        logger.info("Model trained on %d samples", len(X_train))

        # ── 9. Holdout Evaluation ────────────────────────────────────
        y_proba = model.predict_proba(X_test)[:, 1]

        # Threshold optimisation
        threshold_result = optimize_threshold(y_test, y_proba, cfg)
        mlflow.log_metrics({
            "math_threshold": threshold_result["math_threshold"],
            "business_threshold": threshold_result["business_threshold"],
            "holdout_recall_at_biz": threshold_result["recall"],
            "holdout_precision_at_biz": threshold_result["precision"],
            "holdout_f1_at_biz": threshold_result["f1"],
            "holdout_f2_at_biz": threshold_result["f2"],
        })

        # Full holdout metrics at business threshold
        y_pred_biz = (y_proba >= threshold_result["business_threshold"]).astype(int)
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score,
            f1_score, roc_auc_score,
        )
        holdout = {
            "accuracy": accuracy_score(y_test, y_pred_biz),
            "precision": precision_score(y_test, y_pred_biz),
            "recall": recall_score(y_test, y_pred_biz),
            "f1": f1_score(y_test, y_pred_biz),
            "roc_auc": roc_auc_score(y_test, y_proba),
        }
        for k, v in holdout.items():
            mlflow.log_metric(f"holdout_{k}", v)

        logger.info("Holdout — Acc=%.4f  Prec=%.4f  Rec=%.4f  F1=%.4f  AUC=%.4f",
                     *holdout.values())

        # ── 10. Artifacts (plots) ────────────────────────────────────
        plots_dir = pathlib.Path(orig_cwd) / cfg.output.plots_dir
        plots_dir.mkdir(parents=True, exist_ok=True)

        log_confusion_matrix(y_test, y_pred_biz, plots_dir)
        log_feature_importance(model, feature_names, plots_dir)

        mlflow.log_artifacts(str(plots_dir), artifact_path="plots")

        # ── 11. Production Export ────────────────────────────────────
        # Re-train on ALL data for production model
        model_prod = _build_model(cfg, cat_features, feature_names)
        model_prod.fit(X, y)

        export_artifact(
            model=model_prod,
            feature_names=feature_names,
            cat_features=cat_features,
            threshold=threshold_result["business_threshold"],
            holdout_metrics=holdout,
            cv_metrics=cv_metrics,
            cfg=cfg,
        )

        # Register in MLflow
        mlflow.sklearn.log_model(
            model_prod,
            artifact_path="model",
            registered_model_name="TelecomX_Churn",
        )

        logger.info("=" * 60)
        logger.info("Pipeline complete — MLflow run: %s", run.info.run_id)
        logger.info("=" * 60)


# ── Helpers ───────────────────────────────────────────────────────────


def _flatten_dict(d: dict, parent_key: str = "", sep: str = ".", max_depth: int = 3) -> dict:
    """Flatten nested dict for MLflow param logging."""
    items: list[tuple[str, object]] = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict) and max_depth > 0:
            items.extend(_flatten_dict(v, new_key, sep, max_depth - 1).items())
        else:
            items.append((new_key, str(v)[:250]))  # MLflow param length limit
    return dict(items)


if __name__ == "__main__":
    main()
