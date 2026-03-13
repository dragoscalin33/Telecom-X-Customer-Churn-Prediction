"""
Custom metric helpers.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import fbeta_score


def f2_score(y_true, y_pred) -> float:
    """F-beta score with beta=2 (doubles weight on Recall)."""
    return float(fbeta_score(y_true, y_pred, beta=2))


def compute_class_weight_ratio(y: np.ndarray) -> float:
    """Return scale_pos_weight = n_negative / n_positive."""
    n_pos = (y == 1).sum()
    n_neg = (y == 0).sum()
    if n_pos == 0:
        return 1.0
    return float(n_neg / n_pos)
