"""
Data preprocessing pipeline for TelecomX churn prediction.

Loads raw CSV, cleans types, handles missing values, and prepares a
modelling-ready DataFrame.  Every transformation is driven by Hydra
configuration so there are zero magic numbers in this module.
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


def load_raw(cfg: DictConfig) -> pd.DataFrame:
    """Load the raw CSV file specified in *cfg.data.raw_path*.

    Parameters
    ----------
    cfg : DictConfig
        Hydra configuration (needs ``cfg.data.raw_path``).

    Returns
    -------
    pd.DataFrame
        Raw, unprocessed DataFrame.
    """
    path = cfg.data.raw_path
    logger.info("Loading raw data from %s", path)
    df = pd.read_csv(path, low_memory=False)
    logger.info("Loaded %d rows × %d cols", *df.shape)
    return df


def clean(df: pd.DataFrame, cfg: DictConfig) -> pd.DataFrame:
    """Run the full cleaning pipeline on *df*.

    Steps
    -----
    1. Drop duplicates
    2. Coerce numeric types (total_charges, daily_charges)
    3. Drop rows with essential nulls
    4. Ensure binary columns are int
    5. Ensure target column is int
    6. Drop identifier / redundant columns
    7. Log data-quality summary

    Parameters
    ----------
    df  : pd.DataFrame  — raw data
    cfg : DictConfig     — Hydra config (``cfg.data.*``)

    Returns
    -------
    pd.DataFrame — cleaned copy, ready for feature engineering.
    """
    df = df.copy()
    n_before = len(df)

    # 1. Duplicates
    n_dup = df.duplicated().sum()
    if n_dup:
        df = df.drop_duplicates()
        logger.info("Dropped %d duplicate rows", n_dup)

    # 2. Coerce numeric types
    for col in cfg.data.numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # 3. Drop rows with null in essential columns
    essential = [cfg.data.target.column] + list(cfg.data.numeric_columns)
    essential = [c for c in essential if c in df.columns]
    n_null = df[essential].isnull().any(axis=1).sum()
    if n_null:
        df = df.dropna(subset=essential)
        logger.info("Dropped %d rows with nulls in essential columns", n_null)

    # 4. Binary columns → int
    for col in cfg.data.binary_columns:
        if col in df.columns:
            df[col] = df[col].astype(int)

    # 5. Target → int
    target_col = cfg.data.target.column
    df[target_col] = df[target_col].astype(int)

    # 6. Drop id / redundant columns
    cols_to_drop = [c for c in cfg.data.columns_to_drop if c in df.columns]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)
        logger.info("Dropped columns: %s", cols_to_drop)

    n_after = len(df)
    logger.info(
        "Cleaning complete: %d → %d rows (removed %d, %.1f%%)",
        n_before,
        n_after,
        n_before - n_after,
        100 * (n_before - n_after) / max(n_before, 1),
    )

    return df.reset_index(drop=True)
