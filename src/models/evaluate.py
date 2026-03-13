"""
Evaluation utilities: cross-validation, threshold optimisation,
confusion matrix, feature importance, and SHAP explanations.
"""

from __future__ import annotations

import logging
import pathlib
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

if TYPE_CHECKING:
    from omegaconf import DictConfig

logger = logging.getLogger(__name__)


# ── Cross-Validation ──────────────────────────────────────────────────


def run_cv(
    X: pd.DataFrame,
    y: pd.Series,
    cfg: DictConfig,
    cat_features: list[str],
) -> dict[str, float]:
    """Stratified K-Fold CV on the training set.

    Returns dict with mean ± std for each metric.
    """
    from omegaconf import OmegaConf

    # Build a fresh model for CV
    engine = cfg.model.engine
    params = OmegaConf.to_container(cfg.model.params, resolve=True)

    if engine == "lightgbm":
        from lightgbm import LGBMClassifier
        model = LGBMClassifier(**params)
    elif engine == "xgboost":
        from xgboost import XGBClassifier
        params["enable_categorical"] = True
        params["tree_method"] = "hist"
        model = XGBClassifier(**params)
    elif engine == "random_forest":
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OrdinalEncoder
        from sklearn.compose import ColumnTransformer

        ct = ColumnTransformer(
            [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_features)],
            remainder="passthrough",
        )
        model = Pipeline([("encode", ct), ("clf", RandomForestClassifier(**params))])
    elif engine == "logistic":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
        from sklearn.compose import ColumnTransformer

        num_features = [c for c in X.columns if c not in cat_features]
        ct = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features),
            ("num", StandardScaler(), num_features),
        ])
        model = Pipeline([("encode", ct), ("clf", LogisticRegression(**params))])
    else:
        raise ValueError(f"Unknown engine: {engine}")

    needs_encoding = engine in ("random_forest", "logistic")

    skf = StratifiedKFold(
        n_splits=cfg.cv.n_splits,
        shuffle=cfg.cv.shuffle,
        random_state=cfg.cv.random_state,
    )

    # Collect per-fold metrics
    fold_metrics: dict[str, list[float]] = {
        "accuracy": [], "precision": [], "recall": [],
        "f1": [], "f2": [], "roc_auc": [],
    }

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_val)
        y_proba = model.predict_proba(X_val)[:, 1]

        fold_metrics["accuracy"].append(accuracy_score(y_val, y_pred))
        fold_metrics["precision"].append(precision_score(y_val, y_pred))
        fold_metrics["recall"].append(recall_score(y_val, y_pred))
        fold_metrics["f1"].append(f1_score(y_val, y_pred))
        fold_metrics["f2"].append(float(fbeta_score(y_val, y_pred, beta=2)))
        fold_metrics["roc_auc"].append(roc_auc_score(y_val, y_proba))

    result = {}
    for metric_name, scores in fold_metrics.items():
        mean = float(np.mean(scores))
        std = float(np.std(scores))
        result[f"{metric_name}_mean"] = round(mean, 4)
        result[f"{metric_name}_std"] = round(std, 4)
        logger.info("CV %s: %.4f ± %.4f", metric_name, mean, std)

    return result


# ── Threshold Optimisation ────────────────────────────────────────────


def optimize_threshold(
    y_true: pd.Series | np.ndarray,
    y_proba: np.ndarray,
    cfg: DictConfig,
) -> dict[str, float]:
    """Search for optimal probability threshold using F2-score.

    Returns dict with math_threshold, business_threshold, and metrics at
    the business threshold.
    """
    thresholds = np.linspace(
        cfg.threshold.search.range_min,
        cfg.threshold.search.range_max,
        cfg.threshold.search.n_steps,
    )

    best_f2 = -1.0
    best_thr = 0.5

    for thr in thresholds:
        y_pred = (y_proba >= thr).astype(int)
        score = float(fbeta_score(y_true, y_pred, beta=2))
        if score > best_f2:
            best_f2 = score
            best_thr = float(thr)

    math_threshold = round(best_thr, 4)
    biz_threshold = cfg.threshold.business_override

    # Metrics at business threshold
    y_pred_biz = (y_proba >= biz_threshold).astype(int)

    result = {
        "math_threshold": math_threshold,
        "business_threshold": float(biz_threshold),
        "recall": float(recall_score(y_true, y_pred_biz)),
        "precision": float(precision_score(y_true, y_pred_biz)),
        "f1": float(f1_score(y_true, y_pred_biz)),
        "f2": float(fbeta_score(y_true, y_pred_biz, beta=2)),
    }

    logger.info(
        "Threshold — Math optimal=%.4f  Business override=%.4f",
        math_threshold,
        biz_threshold,
    )
    logger.info(
        "At biz threshold: Recall=%.4f  Precision=%.4f  F1=%.4f  F2=%.4f",
        result["recall"], result["precision"], result["f1"], result["f2"],
    )
    return result


# ── Plot: Confusion Matrix ────────────────────────────────────────────


def log_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_dir: pathlib.Path,
) -> pathlib.Path:
    """Plot and save confusion matrix heatmap."""
    import seaborn as sns

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Stayed", "Churned"],
        yticklabels=["Stayed", "Churned"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix (Business Threshold)")
    fig.tight_layout()

    path = output_dir / "confusion_matrix.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("Saved confusion matrix → %s", path)
    return path


# ── Plot: Feature Importance ──────────────────────────────────────────


def log_feature_importance(
    model,
    feature_names: list[str],
    output_dir: pathlib.Path,
    top_n: int = 15,
) -> pathlib.Path:
    """Plot and save feature importance bar chart."""
    import seaborn as sns

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
    else:
        logger.warning("Model has no feature_importances_ or coef_")
        return output_dir / "feature_importance.png"

    df_imp = pd.DataFrame({
        "feature": feature_names,
        "importance": importances,
    }).sort_values("importance", ascending=False).head(top_n)

    fig, ax = plt.subplots(figsize=(10, 7))
    sns.barplot(data=df_imp, x="importance", y="feature", palette="viridis", ax=ax)
    ax.set_title(f"Top {top_n} Feature Importance")
    ax.set_xlabel("Importance")
    fig.tight_layout()

    path = output_dir / "feature_importance.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("Saved feature importance → %s", path)
    return path


# ── SHAP Explanations ─────────────────────────────────────────────────


def compute_shap_values(
    model,
    X: pd.DataFrame,
    output_dir: pathlib.Path,
    max_samples: int = 500,
) -> pathlib.Path | None:
    """Compute and plot SHAP summary. Returns path to saved plot."""
    try:
        import shap
    except ImportError:
        logger.warning("shap not installed — skipping SHAP explanations")
        return None

    X_sample = X.sample(n=min(max_samples, len(X)), random_state=42)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    # For binary classification, shap_values may be a list [class_0, class_1]
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    fig = plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.title("SHAP Feature Impact on Churn Prediction")
    plt.tight_layout()

    path = output_dir / "shap_summary.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved SHAP summary → %s", path)
    return path
