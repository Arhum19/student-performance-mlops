"""Stage 8: the same metrics for every model."""
import numpy as np
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)


def clip_grades(predictions, max_grade: float = 20) -> np.ndarray:
    """A regression model can go slightly below 0 or above 20; a grade cannot."""
    return np.clip(np.asarray(predictions, dtype=float), 0, max_grade)


def score(y_true, y_pred, pass_mark: float) -> dict[str, float]:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    risk_true, risk_pred = y_true < pass_mark, y_pred < pass_mark
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "risk_recall": float(recall_score(risk_true, risk_pred, zero_division=0)),
        "risk_precision": float(precision_score(risk_true, risk_pred, zero_division=0)),
        "risk_f1": float(f1_score(risk_true, risk_pred, zero_division=0)),
    }
