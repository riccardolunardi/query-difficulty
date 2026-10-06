from typing import Dict

import numpy as np
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from scipy.stats import spearmanr


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute a set of regression metrics used for probe evaluation."""
    spearman_corr, _ = spearmanr(y_true, y_pred)
    return {
        "me": np.mean(y_pred - y_true),
        "r2": r2_score(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": root_mean_squared_error(y_true, y_pred),
        "spearman": float(spearman_corr),
    }
