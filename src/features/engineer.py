"""
Feature engineering for TelecomX churn prediction.

Transforms the cleaned DataFrame into a model-ready feature matrix by
creating derived features that capture customer behaviour patterns not
visible in the raw columns.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from omegaconf import DictConfig

logger = logging.getLogger(__name__)


# ── public API ────────────────────────────────────────────────────────


def build_features(df: pd.DataFrame, cfg: DictConfig) -> pd.DataFrame:
    """Create all engineered features on *df*.

    Parameters
    ----------
    df  : pd.DataFrame — cleaned data (output of ``clean()``)
    cfg : DictConfig   — Hydra config (``cfg.features.*``)

    Returns
    -------
    pd.DataFrame with original + engineered columns.
    """
    df = df.copy()

    # 1. Tenure group (lifecycle stage)
    bins = list(cfg.features.engineering.tenure_bins)
    labels = list(cfg.features.engineering.tenure_labels)
    df["tenure_group"] = pd.cut(
        df["tenure"], bins=bins, labels=labels, right=True,
    ).astype(int)
    logger.info("Created tenure_group (bins=%s)", bins)

    # 2. Average monthly charge normalised by tenure
    df["avg_monthly_charge"] = np.where(
        df["tenure"] > 0,
        df["total_charges"] / df["tenure"],
        df["monthly_charges"],
    )

    # 3. Total number of subscribed services
    service_cols = [
        "phone_service", "multiple_lines", "online_security",
        "online_backup", "device_protection", "tech_support",
        "streaming_tv", "streaming_movies",
    ]
    existing = [c for c in service_cols if c in df.columns]
    df["total_services"] = df[existing].sum(axis=1)

    # 4. Premium support flag (online_security + tech_support)
    df["has_premium_support"] = (
        (df.get("online_security", 0) == 1) & (df.get("tech_support", 0) == 1)
    ).astype(int)

    # 5. Streaming bundle flag
    df["has_streaming_bundle"] = (
        (df.get("streaming_tv", 0) == 1) & (df.get("streaming_movies", 0) == 1)
    ).astype(int)

    # 6. Charge per service (value efficiency)
    df["charge_per_service"] = np.where(
        df["total_services"] > 0,
        df["monthly_charges"] / df["total_services"],
        df["monthly_charges"],
    )

    # 7. New customer flag
    threshold = cfg.features.engineering.new_customer_threshold
    df["is_new_customer"] = (df["tenure"] <= threshold).astype(int)

    # 8. Gender encoding (simple binary)
    if "gender" in df.columns:
        df["gender_encoded"] = (df["gender"].str.lower() == "male").astype(int)

    logger.info("Feature engineering complete — %d columns", df.shape[1])
    return df


def select_features(
    df: pd.DataFrame,
    cfg: DictConfig,
) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    """Select the final feature matrix and target vector.

    Parameters
    ----------
    df  : pd.DataFrame with engineered features.
    cfg : DictConfig

    Returns
    -------
    X               : pd.DataFrame  (features only)
    y               : pd.Series     (target)
    feature_names   : list[str]     (all feature column names)
    cat_features    : list[str]     (categorical feature column names)
    """
    target = cfg.data.target.column

    # Resolve feature lists from config
    cat_cols = [c for c in cfg.features.categorical if c in df.columns]
    num_cols = [c for c in cfg.features.numerical if c in df.columns]
    feature_names = cat_cols + num_cols

    # Ensure categoricals are string type for LightGBM / CatBoost
    for col in cat_cols:
        df[col] = df[col].astype("category")

    X = df[feature_names].copy()
    y = df[target].copy()

    logger.info(
        "Selected %d features (%d cat, %d num) — target '%s'",
        len(feature_names),
        len(cat_cols),
        len(num_cols),
        target,
    )
    return X, y, feature_names, cat_cols
