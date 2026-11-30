"""PyTorch sliding-window spatio-temporal datasets, DataLoaders, and synthetic generator."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from cist_gnn.config import HumidityFeature, ImputationMethod, ScalerType
from cist_gnn.data.preprocessing import (
    PreparedSplits,
    get_feature_names,
    prepare_splits_from_array,
)
from cist_gnn.data.stations import BEIJING_STATIONS, get_beijing_coordinates
from cist_gnn.graph.topology import pairwise_haversine_matrix


class SlidingWindowSpatioTemporalDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Sliding-window spatio-temporal Dataset producing (X, y) pairs with strict target isolation.

    Given normalized data of shape [T, N, F]:
      - Sample `idx` covers input window `[idx .. idx + lookback_window - 1]` -> shape `[N, L, F]`
      - Target is PM2.5 at `target_i = origin_i + forecast_horizon` -> shape `[N, 1]`
    """

    def __init__(
        self,
        data: np.ndarray,
        lookback_window: int = 12,
        forecast_horizon: int = 1,
        target_feature_index: int = 0,
        timestamps: np.ndarray | None = None,
    ) -> None:
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D array [T, N, F], got shape {arr.shape}")
        if lookback_window < 1 or forecast_horizon < 1:
            raise ValueError("lookback_window and forecast_horizon must be >= 1")

        total_steps = arr.shape[0]
        num_samples = total_steps - lookback_window - forecast_horizon + 1
        if num_samples < 1:
            raise ValueError(
                f"Not enough timesteps ({total_steps}) for lookback={lookback_window} "
                f"and horizon={forecast_horizon}."
            )

        self.data = arr
        self.timestamps = timestamps
        self.lookback_window = lookback_window
        self.forecast_horizon = forecast_horizon
        self.target_feature_index = target_feature_index
        self._num_samples = num_samples

    def __len__(self) -> int:
        return self._num_samples

    def window_indices(self, idx: int) -> tuple[int, int, int]:
        """Return (start_i, origin_i, target_i) for leakage auditing."""
        if idx < 0:
            idx += self._num_samples
        if idx < 0 or idx >= self._num_samples:
            raise IndexError(f"Sample index {idx} out of range [0, {self._num_samples})")
        start_i = idx
        origin_i = idx + self.lookback_window - 1
        target_i = origin_i + self.forecast_horizon
        return start_i, origin_i, target_i

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start_i, origin_i, target_i = self.window_indices(idx)
        # Slice [L, N, F] -> transpose to [N, L, F]
        x_window = np.transpose(self.data[start_i : origin_i + 1], (1, 0, 2)).copy()
        # Target at t + h: [N, 1]
        y_target = self.data[target_i, :, self.target_feature_index : self.target_feature_index + 1].copy()
        return torch.from_numpy(x_window), torch.from_numpy(y_target)


def create_dataloaders(
    splits: PreparedSplits,
    lookback_window: int = 12,
    forecast_horizon: int = 1,
    batch_size: int = 32,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build Train (shuffled), Validation (sequential), and Test (sequential) DataLoaders."""
    train_ds = SlidingWindowSpatioTemporalDataset(
        splits.train_data,
        lookback_window=lookback_window,
        forecast_horizon=forecast_horizon,
        timestamps=splits.train_timestamps,
    )
    val_ds = SlidingWindowSpatioTemporalDataset(
        splits.val_data,
        lookback_window=lookback_window,
        forecast_horizon=forecast_horizon,
        timestamps=splits.val_timestamps,
    )
    test_ds = SlidingWindowSpatioTemporalDataset(
        splits.test_data,
        lookback_window=lookback_window,
        forecast_horizon=forecast_horizon,
        timestamps=splits.test_timestamps,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )
    return train_loader, val_loader, test_loader


def generate_synthetic_beijing_data(
    num_timesteps: int = 400,
    humidity_feature: HumidityFeature = "RH",
    scaler_type: ScalerType = "standard",
    imputation_method: ImputationMethod = "linear_bidirectional",
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.10,
    test_ratio: float = 0.20,
) -> PreparedSplits:
    """Generate correlated 12-station hourly air-quality data for fast end-to-end smoke tests."""
    rng = np.random.default_rng(seed)
    feature_names = get_feature_names(humidity_feature)
    station_names = [s.name for s in BEIJING_STATIONS]
    n_stations = len(BEIJING_STATIONS)
    n_features = len(feature_names)

    coords = get_beijing_coordinates()
    dist_km = pairwise_haversine_matrix(coords)
    spatial_weights = np.exp(-dist_km / 25.0)
    spatial_weights /= spatial_weights.sum(axis=1, keepdims=True)

    t_idx = np.arange(num_timesteps, dtype=np.float64)
    diurnal = np.sin(2.0 * np.pi * t_idx / 24.0)
    synoptic = np.cos(2.0 * np.pi * t_idx / 168.0)

    # AR(1) spatially coupled latent pollution field
    pm25 = np.zeros((num_timesteps, n_stations), dtype=np.float64)
    station_bias = rng.uniform(50.0, 95.0, size=n_stations)
    pm25[0] = station_bias + rng.normal(0.0, 8.0, size=n_stations)
    for t in range(1, num_timesteps):
        neighbor_avg = spatial_weights @ pm25[t - 1]
        forcing = 18.0 * diurnal[t] + 25.0 * synoptic[t]
        pm25[t] = (
            0.78 * pm25[t - 1]
            + 0.18 * neighbor_avg
            + 0.04 * (station_bias + forcing)
            + rng.normal(0.0, 4.0, size=n_stations)
        )
    pm25 = np.clip(pm25, 5.0, 500.0)

    raw = np.zeros((num_timesteps, n_stations, n_features), dtype=np.float64)
    raw[:, :, 0] = pm25                                                                 # PM2.5
    raw[:, :, 1] = np.clip(pm25 * 1.35 + rng.normal(10.0, 8.0, pm25.shape), 10.0, 650.0)  # PM10
    raw[:, :, 2] = np.clip(0.35 * pm25 + 22.0 + rng.normal(0.0, 5.0, pm25.shape), 2.0, 200.0)  # NO2
    raw[:, :, 3] = np.clip(10.0 * pm25 + 400.0 + rng.normal(0.0, 80.0, pm25.shape), 100.0, 5000.0)  # CO
    raw[:, :, 4] = np.clip(0.18 * pm25 + 8.0 + rng.normal(0.0, 3.0, pm25.shape), 1.0, 150.0)  # SO2
    raw[:, :, 5] = np.clip(55.0 - 0.15 * pm25 + 20.0 * diurnal[:, None] + rng.normal(0.0, 5.0, pm25.shape), 2.0, 220.0)  # O3
    raw[:, :, 6] = 14.0 + 7.0 * diurnal[:, None] + rng.normal(0.0, 1.2, pm25.shape)     # TEMP
    if humidity_feature == "RH":
        raw[:, :, 7] = np.clip(55.0 - 12.0 * diurnal[:, None] + rng.normal(0.0, 4.0, pm25.shape), 10.0, 100.0)
    elif humidity_feature == "DEWP":
        raw[:, :, 7] = raw[:, :, 6] - rng.uniform(3.0, 12.0, pm25.shape)
    else:  # PRES
        raw[:, :, 7] = 1013.0 + 6.0 * synoptic[:, None] + rng.normal(0.0, 1.5, pm25.shape)
    raw[:, :, 8] = np.clip(2.2 - 0.006 * pm25 + rng.normal(0.0, 0.5, pm25.shape), 0.1, 12.0)  # WSPM

    timestamps = np.arange(
        np.datetime64("2013-03-01T00:00"),
        np.datetime64("2013-03-01T00:00") + np.timedelta64(num_timesteps, "h"),
        np.timedelta64(1, "h"),
    )

    return prepare_splits_from_array(
        raw_data=raw,
        timestamps=timestamps,
        feature_names=feature_names,
        station_names=station_names,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        scaler_type=scaler_type,
        imputation_method=imputation_method,
    )
