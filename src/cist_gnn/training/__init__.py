"""Training loop, early stopping, and unscaled evaluation metrics."""

from cist_gnn.training.metrics import (
    compute_per_station_metrics,
    compute_regression_metrics,
)
from cist_gnn.training.trainer import (
    BaselineTrainer,
    EarlyStopping,
    EvaluationResult,
    TrainingResult,
)

__all__ = [
    "BaselineTrainer",
    "EarlyStopping",
    "EvaluationResult",
    "TrainingResult",
    "compute_per_station_metrics",
    "compute_regression_metrics",
]
