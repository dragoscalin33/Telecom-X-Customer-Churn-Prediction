"""
Schema-based data validation using Pandera.

Falls back to lightweight manual assertions when Pandera is not
installed, keeping the pipeline functional in minimal environments.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from omegaconf import DictConfig

logger = logging.getLogger(__name__)

# ── Try to import Pandera ─────────────────────────────────────────────
try:
    import pandera as pa
    from pandera import Column, Check, DataFrameSchema

    _HAS_PANDERA = True
except ImportError:
    _HAS_PANDERA = False
    logger.warning("pandera not installed — using lightweight assertions")


# ── public API ────────────────────────────────────────────────────────


def validate(df: pd.DataFrame, cfg: DictConfig) -> pd.DataFrame:
    """Validate *df* against the schema defined by *cfg*.

    Parameters
    ----------
    df  : pd.DataFrame
    cfg : DictConfig

    Returns
    -------
    pd.DataFrame — the same DataFrame (raises on failure).
    """
    if _HAS_PANDERA:
        return _validate_pandera(df, cfg)
    return _validate_manual(df, cfg)


# ── Pandera path ──────────────────────────────────────────────────────


def _validate_pandera(df: pd.DataFrame, cfg: DictConfig) -> pd.DataFrame:
    """Full validation with Pandera schemas."""

    columns: dict[str, Column] = {}

    # Target
    target = cfg.data.target.column
    columns[target] = Column(int, Check.isin([0, 1]), nullable=False)

    # Binary columns
    for col in cfg.data.binary_columns:
        if col in df.columns:
            columns[col] = Column(int, Check.isin([0, 1]), nullable=False)

    # Numeric columns
    for col in cfg.data.numeric_columns:
        if col in df.columns:
            columns[col] = Column(
                float,
                [Check.greater_than_or_equal_to(0)],
                nullable=False,
                coerce=True,
            )

    # Categorical columns
    for col in cfg.data.categorical_raw:
        if col in df.columns:
            columns[col] = Column(str, nullable=False)

    schema = DataFrameSchema(
        columns=columns,
        strict=False,   # allow extra columns
        coerce=True,
    )

    validated = schema.validate(df, lazy=True)
    logger.info("Pandera validation passed (%d rows)", len(validated))
    return validated


# ── Manual fallback ───────────────────────────────────────────────────


def _validate_manual(df: pd.DataFrame, cfg: DictConfig) -> pd.DataFrame:
    """Lightweight assertions when Pandera is unavailable."""

    target = cfg.data.target.column
    assert target in df.columns, f"Missing target column: {target}"
    assert df[target].isin([0, 1]).all(), "Target must be binary (0/1)"
    assert len(df) >= cfg.data.quality.min_rows, (
        f"Too few rows: {len(df)} < {cfg.data.quality.min_rows}"
    )

    null_pct = df.isnull().mean()
    bad_cols = null_pct[null_pct > cfg.data.quality.max_null_pct]
    assert bad_cols.empty, f"Columns exceed null threshold: {bad_cols.to_dict()}"

    for col in cfg.data.numeric_columns:
        if col in df.columns:
            assert pd.api.types.is_numeric_dtype(df[col]), (
                f"{col} should be numeric"
            )

    logger.info("Manual validation passed (%d rows)", len(df))
    return df
