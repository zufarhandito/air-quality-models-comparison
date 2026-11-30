"""Statistical hypothesis testing for BAB 3: Diebold-Mariano (Eq. 3.4) & Benjamini-Hochberg FDR."""

from __future__ import annotations

import math
from typing import Literal, Sequence

import numpy as np


def _normal_two_sided_pvalue(z: float) -> float:
    return float(math.erfc(abs(z) / math.sqrt(2.0)))


def diebold_mariano_test(
    y_true: np.ndarray,
    y_pred_1: np.ndarray,
    y_pred_2: np.ndarray,
    horizon: int = 1,
    loss: Literal["mae", "mse"] = "mae",
) -> dict[str, float]:
    """Two-sided Diebold-Mariano test with Newey-West HAC long-run variance (BAB 3 Eq. 3.4).

    Computes loss differential d_t = L(e_1,t) - L(e_2,t) averaged across stations per timestep
    (preserving temporal ordering for autocorrelation-consistent variance up to lag h - 1).
    Interpretation:
      - mean_diff < 0 (dm_stat < 0) => Model 1 has LOWER loss than Model 2.
      - mean_diff > 0 (dm_stat > 0) => Model 2 has LOWER loss than Model 1.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    p1 = np.asarray(y_pred_1, dtype=np.float64)
    p2 = np.asarray(y_pred_2, dtype=np.float64)
    if not (yt.shape == p1.shape == p2.shape):
        raise ValueError(f"Shape mismatch: {yt.shape}, {p1.shape}, {p2.shape}")

    e1 = yt - p1
    e2 = yt - p2
    if loss == "mae":
        l1, l2 = np.abs(e1), np.abs(e2)
    elif loss == "mse":
        l1, l2 = e1 ** 2, e2 ** 2
    else:
        raise ValueError(f"loss must be 'mae' or 'mse', got {loss!r}")

    # Average loss per timestep across stations if 2D [M, N] so autocorrelation lag is in hours
    d = (l1 - l2).mean(axis=1) if l1.ndim >= 2 else (l1 - l2).reshape(-1)
    m = len(d)
    if m < 3:
        return {"dm_stat": 0.0, "p_value": 1.0, "mean_diff": float(np.mean(d)) if m else 0.0, "n": float(m)}

    d_bar = float(np.mean(d))
    dc = d - d_bar

    # Newey-West Bartlett-weighted long-run variance up to lag = min(max(horizon - 1, 0), m - 2)
    max_lag = min(max(int(horizon) - 1, 0), m - 2)
    gamma0 = float(np.dot(dc, dc) / m)
    long_run_var = gamma0
    for k in range(1, max_lag + 1):
        weight = 1.0 - (k / (max_lag + 1.0))
        gamma_k = float(np.dot(dc[k:], dc[:-k]) / m)
        long_run_var += 2.0 * weight * gamma_k

    # Guard against tiny/negative numerical variance
    var_d_bar = max(long_run_var / m, 1e-12)
    dm_stat = d_bar / math.sqrt(var_d_bar)
    # Harvey-Leybourne-Newbold (HLN) small-sample finite adjustment
    h_eff = max(1, min(int(horizon), m - 1))
    hln_factor = math.sqrt(max((m + 1.0 - 2.0 * h_eff + (h_eff * (h_eff - 1.0)) / m) / m, 1e-6))
    dm_hln = dm_stat * hln_factor
    p_val = _normal_two_sided_pvalue(dm_hln)

    return {
        "dm_stat": float(dm_hln),
        "p_value": float(p_val),
        "mean_diff": float(d_bar),
        "n": float(m),
    }


def benjamini_hochberg_fdr(p_values: Sequence[float]) -> list[float]:
    """Compute Benjamini-Hochberg FDR-adjusted q-values across multiple comparisons."""
    p_arr = np.asarray(p_values, dtype=np.float64)
    n = len(p_arr)
    if n == 0:
        return []
    order = np.argsort(p_arr)
    sorted_p = p_arr[order]
    ranks = np.arange(1, n + 1, dtype=np.float64)
    raw_q = sorted_p * (n / ranks)
    # Enforce monotonicity from right to left and clamp to [0, 1]
    adj_sorted = np.minimum.accumulate(raw_q[::-1])[::-1]
    adj_sorted = np.clip(adj_sorted, 0.0, 1.0)
    out = np.empty(n, dtype=np.float64)
    out[order] = adj_sorted
    return [float(x) for x in out]
