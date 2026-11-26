"""Unscaled regression evaluation metrics (Spec Section 6.2)."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute MAE, RMSE, and R^2 on unscaled values in original units (ug/m^3).

    Formulas (Spec Section 6.2):
      - MAE  = (1 / M) * sum(|y_true - y_pred|)
      - RMSE = sqrt((1 / M) * sum((y_true - y_pred)^2))
      - R^2  = 1.0 - (sum((y_true - y_pred)^2) / sum((y_true - y_mean)^2))
    """
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")
    if yt.size == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")

    diff = yt - yp
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))

    ss_res = float(np.sum(diff ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot == 0.0:
        r2 = 1.0 if ss_res == 0.0 else 0.0
    else:
        r2 = float(1.0 - (ss_res / ss_tot))

    return {"mae": mae, "rmse": rmse, "r2": r2}


def compute_per_station_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    station_names: Sequence[str],
) -> dict[str, dict[str, float]]:
    """Compute per-station MAE, RMSE, and R^2 from arrays of shape [M, N] or [M, N, 1]."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.ndim == 3 and yt.shape[-1] == 1:
        yt = yt[..., 0]
    if yp.ndim == 3 and yp.shape[-1] == 1:
        yp = yp[..., 0]
    if yt.ndim != 2 or yp.ndim != 2:
        raise ValueError(f"Expected 2D [M, N] arrays, got {yt.shape} and {yp.shape}")
    if yt.shape[1] != len(station_names):
        raise ValueError(
            f"Station count mismatch: arrays have {yt.shape[1]} stations, "
            f"got {len(station_names)} names."
        )

    return {
        name: compute_regression_metrics(yt[:, idx], yp[:, idx])
        for idx, name in enumerate(station_names)
    }
