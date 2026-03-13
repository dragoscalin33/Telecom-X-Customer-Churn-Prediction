"""
Model export to joblib artifact with full metadata.

The exported artifact is a self-contained dict that includes the trained
model, feature lists, threshold, and all metrics needed by the serving
layer.
"""

from __future__ import annotations

import logging
import pathlib
from typing import TYPE_CHECKING

import joblib
from omegaconf import OmegaConf

if TYPE_CHECKING:
    from omegaconf import DictConfig

logger = logging.getLogger(__name__)

ARTIFACT_FILENAME = "churn_classifier_{version}.joblib"


def export_artifact(
    model,
    feature_names: list[str],
    cat_features: list[str],
    threshold: float,
    holdout_metrics: dict,
    cv_metrics: dict,
    cfg: DictConfig,
) -> pathlib.Path:
    """Bundle model + metadata into a single joblib file.

    Parameters
    ----------
    model           : trained sklearn-compatible estimator
    feature_names   : ordered list of feature column names
    cat_features    : subset that are categorical
    threshold       : business decision threshold
    holdout_metrics : dict of holdout evaluation metrics
    cv_metrics      : dict of cross-validation metrics
    cfg             : full Hydra config

    Returns
    -------
    pathlib.Path — path to the saved artifact.
    """
    artifacts_dir = pathlib.Path(cfg.output.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    version = cfg.model.name
    filename = ARTIFACT_FILENAME.format(version=version)
    path = artifacts_dir / filename

    artifact = {
        "model": model,
        "features": feature_names,
        "cat_features": cat_features,
        "metadata": {
            "version": version,
            "engine": cfg.model.engine,
            "threshold": threshold,
            "holdout_metrics": holdout_metrics,
            "cv_metrics": cv_metrics,
            "config": OmegaConf.to_container(cfg, resolve=True),
        },
    }

    joblib.dump(artifact, path, compress=3)
    logger.info("Exported artifact → %s (%.1f MB)", path, path.stat().st_size / 1e6)
    return path


def load_artifact(path: str | pathlib.Path) -> dict:
    """Load a previously exported artifact.

    Returns
    -------
    dict with keys: model, features, cat_features, metadata
    """
    artifact = joblib.load(path)
    logger.info(
        "Loaded artifact v=%s  threshold=%.4f",
        artifact["metadata"]["version"],
        artifact["metadata"]["threshold"],
    )
    return artifact
