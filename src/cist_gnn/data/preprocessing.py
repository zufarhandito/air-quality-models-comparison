"""Preprocessing, train-only scaling, imputation, and chronological splitting for CIST-GNN."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np
import pandas as pd

from cist_gnn.config import HumidityFeature, ImputationMethod, ScalerType
from cist_gnn.data.stations import BEIJING_STATIONS

# Exact Figure 7 feature order from Chauhan et al. (2026)
BASE_FEATURES_PREFIX: tuple[str, ...] = ("PM2.5", "PM10", "NO2", "CO", "SO2", "O3", "TEMP")
BASE_FEATURES_SUFFIX: tuple[str, ...] = ("WSPM",)


def get_feature_names(humidity_feature: HumidityFeature = "RH") -> list[str]:
    """Return the 9 input features in paper Figure 7 order with configurable channel #8."""
    if humidity_feature not in ("RH", "DEWP", "PRES"):
        raise ValueError(
            f"humidity_feature must be one of 'RH', 'DEWP', 'PRES'; got {humidity_feature!r}"
        )
    return [*BASE_FEATURES_PREFIX, humidity_feature, *BASE_FEATURES_SUFFIX]


def compute_relative_humidity(
    temp_c: np.ndarray | pd.Series,
    dewp_c: np.ndarray | pd.Series,
) -> np.ndarray:
    """Derive Relative Humidity (%) from Temperature (°C) and Dew Point (°C) via Magnus formula.

    RH = 100 * exp((a * T_d) / (b + T_d) - (a * T) / (b + T)), clipped to [0, 100].
    Preserves NaN values wherever either input is NaN.
    """
    t = np.asarray(temp_c, dtype=np.float64)
    td = np.asarray(dewp_c, dtype=np.float64)
    a = 17.625
    b = 243.04
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        rh = 100.0 * np.exp((a * td) / (b + td) - (a * t) / (b + t))
        rh = np.clip(rh, 0.0, 100.0)
    rh = np.where(np.isnan(t) | np.isnan(td), np.nan, rh)
    return rh.astype(np.float64)


def impute_linear_bidirectional(df: pd.DataFrame) -> pd.DataFrame:
    """Chauhan et al. (2026) Sec 4.2: Linear interpolation + bidirectional boundary fill.

    Applied strictly within each split and per station (zero cross-split or cross-station leakage).
    """
    return df.interpolate(method="linear", axis=0, limit_direction="both").ffill().bfill()


def impute_causal(df: pd.DataFrame) -> pd.DataFrame:
    """Strict causal forward-fill along time axis (never backfills from future timesteps)."""
    return df.ffill()


@runtime_checkable
class TargetScaler(Protocol):
    """Protocol for train-only feature & target scalers."""

    is_fitted: bool
    fitted_on_timesteps: int
    fitted_max_timestamp: Any
    target_index: int

    def fit(self, train_data: np.ndarray, timestamps: np.ndarray | None = None) -> TargetScaler: ...
    def transform(self, data: np.ndarray) -> np.ndarray: ...
    def inverse_transform_target(self, y_norm: np.ndarray) -> np.ndarray: ...
    def to_dict(self) -> dict[str, Any]: ...


class TrainOnlyStandardScaler:
    """Z-score standardization fit strictly on the Training split (Chauhan et al., 2026 Sec 4.2)."""

    def __init__(self, target_index: int = 0, eps: float = 1e-8) -> None:
        self.target_index = target_index
        self.eps = eps
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        self.is_fitted: bool = False
        self.fitted_on_timesteps: int = 0
        self.fitted_max_timestamp: Any = None

    def fit(
        self,
        train_data: np.ndarray,
        timestamps: np.ndarray | None = None,
    ) -> TrainOnlyStandardScaler:
        arr = np.asarray(train_data, dtype=np.float64)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D train_data [T, N, F], got shape {arr.shape}")
        mean = arr.mean(axis=(0, 1))
        std = arr.std(axis=(0, 1))
        std = np.where(std < self.eps, 1.0, std)

        self.mean = mean.astype(np.float64)
        self.std = std.astype(np.float64)
        self.is_fitted = True
        self.fitted_on_timesteps = int(arr.shape[0])
        self.fitted_max_timestamp = (
            timestamps[-1] if timestamps is not None and len(timestamps) > 0 else None
        )
        return self

    def transform(self, data: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self.mean is None or self.std is None:
            raise RuntimeError("TrainOnlyStandardScaler must be fitted before calling transform().")
        arr = np.asarray(data, dtype=np.float64)
        return ((arr - self.mean) / self.std).astype(np.float32)

    def inverse_transform_target(self, y_norm: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self.mean is None or self.std is None:
            raise RuntimeError("TrainOnlyStandardScaler must be fitted before inverse_transform_target().")
        arr = np.asarray(y_norm, dtype=np.float64)
        t_mean = float(self.mean[self.target_index])
        t_std = float(self.std[self.target_index])
        return (arr * t_std + t_mean).astype(np.float64)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "standard",
            "target_index": self.target_index,
            "mean": None if self.mean is None else self.mean.tolist(),
            "std": None if self.std is None else self.std.tolist(),
            "fitted_on_timesteps": self.fitted_on_timesteps,
            "fitted_max_timestamp": (
                None if self.fitted_max_timestamp is None else str(self.fitted_max_timestamp)
            ),
        }


class TrainOnlyMinMaxScaler:
    """Min-Max normalization [0, 1] fit strictly on the Training split (Spec Sec 2.3)."""

    def __init__(self, target_index: int = 0, eps: float = 1e-8) -> None:
        self.target_index = target_index
        self.eps = eps
        self.data_min: np.ndarray | None = None
        self.data_max: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.is_fitted: bool = False
        self.fitted_on_timesteps: int = 0
        self.fitted_max_timestamp: Any = None

    def fit(
        self,
        train_data: np.ndarray,
        timestamps: np.ndarray | None = None,
    ) -> TrainOnlyMinMaxScaler:
        arr = np.asarray(train_data, dtype=np.float64)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D train_data [T, N, F], got shape {arr.shape}")
        dmin = arr.min(axis=(0, 1))
        dmax = arr.max(axis=(0, 1))
        span = dmax - dmin
        scale = np.where(span < self.eps, 1.0, span)

        self.data_min = dmin.astype(np.float64)
        self.data_max = dmax.astype(np.float64)
        self.scale_ = scale.astype(np.float64)
        self.is_fitted = True
        self.fitted_on_timesteps = int(arr.shape[0])
        self.fitted_max_timestamp = (
            timestamps[-1] if timestamps is not None and len(timestamps) > 0 else None
        )
        return self

    def transform(self, data: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self.data_min is None or self.scale_ is None:
            raise RuntimeError("TrainOnlyMinMaxScaler must be fitted before calling transform().")
        arr = np.asarray(data, dtype=np.float64)
        return ((arr - self.data_min) / self.scale_).astype(np.float32)

    def inverse_transform_target(self, y_norm: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self.data_min is None or self.scale_ is None:
            raise RuntimeError("TrainOnlyMinMaxScaler must be fitted before inverse_transform_target().")
        arr = np.asarray(y_norm, dtype=np.float64)
        t_min = float(self.data_min[self.target_index])
        t_scale = float(self.scale_[self.target_index])
        return (arr * t_scale + t_min).astype(np.float64)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "minmax",
            "target_index": self.target_index,
            "data_min": None if self.data_min is None else self.data_min.tolist(),
            "data_max": None if self.data_max is None else self.data_max.tolist(),
            "fitted_on_timesteps": self.fitted_on_timesteps,
            "fitted_max_timestamp": (
                None if self.fitted_max_timestamp is None else str(self.fitted_max_timestamp)
            ),
        }


@dataclass
class PreparedSplits:
    """Normalized, leakage-verified chronological Train / Validation / Test splits."""

    train_data: np.ndarray        # [T_train, N, F]
    val_data: np.ndarray          # [T_val, N, F]
    test_data: np.ndarray         # [T_test, N, F]
    train_timestamps: np.ndarray  # [T_train]
    val_timestamps: np.ndarray    # [T_val]
    test_timestamps: np.ndarray   # [T_test]
    scaler: TargetScaler
    feature_names: list[str]
    station_names: list[str]


def chronological_split(
    data: np.ndarray,
    timestamps: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.10,
    test_ratio: float = 0.20,
) -> tuple[
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
]:
    """Split [T, N, F] spatio-temporal array and timestamps chronologically without shuffling."""
    ratio_sum = train_ratio + val_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratio_sum:.6f}")

    total_steps = len(data)
    if len(timestamps) != total_steps:
        raise ValueError(
            f"Length mismatch: data has {total_steps} timesteps vs {len(timestamps)} timestamps."
        )

    n_train = int(total_steps * train_ratio)
    n_val = int(total_steps * val_ratio)
    if n_train < 2 or n_val < 2 or (total_steps - n_train - n_val) < 2:
        raise ValueError(
            f"Dataset too small ({total_steps} timesteps) for splits "
            f"({train_ratio}, {val_ratio}, {test_ratio})."
        )

    train_slice = (data[:n_train], timestamps[:n_train])
    val_slice = (data[n_train : n_train + n_val], timestamps[n_train : n_train + n_val])
    test_slice = (data[n_train + n_val :], timestamps[n_train + n_val :])
    return train_slice, val_slice, test_slice


def _impute_split_per_station(
    split_arr: np.ndarray,
    imputation_method: ImputationMethod,
    feature_names: Sequence[str],
    carry_in_last_valid: np.ndarray | None = None,
) -> np.ndarray:
    """Impute missing values strictly within a single split and per station (no cross-station fill)."""
    t_len, n_stations, n_features = split_arr.shape
    out = np.empty((t_len, n_stations, n_features), dtype=np.float64)

    for s_idx in range(n_stations):
        df = pd.DataFrame(split_arr[:, s_idx, :], columns=list(feature_names))
        if imputation_method == "linear_bidirectional":
            filled = impute_linear_bidirectional(df).to_numpy(dtype=np.float64)
        elif imputation_method == "causal_ffill":
            if carry_in_last_valid is not None:
                # Strictly causal carry-forward from previous split's final observed state
                seed_row = pd.DataFrame(
                    carry_in_last_valid[s_idx : s_idx + 1, :],
                    columns=list(feature_names),
                )
                combined = pd.concat([seed_row, df], ignore_index=True)
                filled = impute_causal(combined).iloc[1:].to_numpy(dtype=np.float64)
            else:
                filled = impute_causal(df).to_numpy(dtype=np.float64)
        else:
            raise ValueError(f"Unsupported imputation_method: {imputation_method!r}")
        out[:, s_idx, :] = filled

    return out


def prepare_splits_from_array(
    raw_data: np.ndarray,
    timestamps: np.ndarray,
    feature_names: Sequence[str],
    station_names: Sequence[str],
    train_ratio: float = 0.70,
    val_ratio: float = 0.10,
    test_ratio: float = 0.20,
    scaler_type: ScalerType = "standard",
    imputation_method: ImputationMethod = "linear_bidirectional",
) -> PreparedSplits:
    """Chronologically split, per-split impute, and train-only scale a raw [T, N, F] array."""
    arr = np.asarray(raw_data, dtype=np.float64)
    ts = np.asarray(timestamps)
    if arr.ndim != 3:
        raise ValueError(f"Expected raw_data shape [T, N, F], got {arr.shape}")

    # Step 1: Chronological split BEFORE any imputation or scaling (zero cross-split leakage)
    (tr_raw, tr_ts), (va_raw, va_ts), (te_raw, te_ts) = chronological_split(
        arr, ts, train_ratio=train_ratio, val_ratio=val_ratio, test_ratio=test_ratio
    )

    # Step 2: Per-split imputation per station
    tr_imp = _impute_split_per_station(tr_raw, imputation_method, feature_names)

    if imputation_method == "causal_ffill":
        # Drop any leading rows in train that remain NaN (since causal ffill never backfills)
        valid_train_mask = np.isfinite(tr_imp).all(axis=(1, 2))
        tr_imp = tr_imp[valid_train_mask]
        tr_ts = tr_ts[valid_train_mask]
        if len(tr_imp) < 2:
            raise ValueError("Too few valid training timesteps remaining after causal_ffill.")

        va_imp = _impute_split_per_station(
            va_raw, imputation_method, feature_names, carry_in_last_valid=tr_imp[-1]
        )
        te_imp = _impute_split_per_station(
            te_raw, imputation_method, feature_names, carry_in_last_valid=va_imp[-1]
        )
    else:
        va_imp = _impute_split_per_station(va_raw, imputation_method, feature_names)
        te_imp = _impute_split_per_station(te_raw, imputation_method, feature_names)

    # Edge-case fallback if an entire station-feature column in any split was 100% NaN:
    # Fill strictly using Training split feature means (never Val/Test statistics).
    train_feat_means = np.nanmean(tr_imp, axis=(0, 1))
    train_feat_means = np.where(np.isfinite(train_feat_means), train_feat_means, 0.0)
    for split_arr in (tr_imp, va_imp, te_imp):
        if not np.isfinite(split_arr).all():
            nan_mask = ~np.isfinite(split_arr)
            broadcast_means = np.broadcast_to(train_feat_means[None, None, :], split_arr.shape)
            split_arr[nan_mask] = broadcast_means[nan_mask]

    # Step 3: Fit scaler STRICTLY on Training split
    scaler: TargetScaler
    if scaler_type == "standard":
        scaler = TrainOnlyStandardScaler(target_index=0).fit(tr_imp, timestamps=tr_ts)
    elif scaler_type == "minmax":
        scaler = TrainOnlyMinMaxScaler(target_index=0).fit(tr_imp, timestamps=tr_ts)
    else:
        raise ValueError(f"Unsupported scaler_type: {scaler_type!r}")

    return PreparedSplits(
        train_data=scaler.transform(tr_imp),
        val_data=scaler.transform(va_imp),
        test_data=scaler.transform(te_imp),
        train_timestamps=tr_ts,
        val_timestamps=va_ts,
        test_timestamps=te_ts,
        scaler=scaler,
        feature_names=list(feature_names),
        station_names=list(station_names),
    )


def _resolve_station_csv(data_dir: Path, filename: str) -> Path:
    """Locate a PRSA station CSV directly in data_dir or nested subdirectories."""
    direct = data_dir / filename
    if direct.exists():
        return direct
    matches = list(data_dir.rglob(filename))
    if matches:
        return matches[0]
    raise FileNotFoundError(
        f"Missing required station CSV '{filename}' under '{data_dir.resolve()}'. "
        "Download or place all 12 PRSA_Data_*.csv files in data_dir."
    )


def prepare_beijing_splits(
    data_dir: str | Path,
    humidity_feature: HumidityFeature = "RH",
    train_ratio: float = 0.70,
    val_ratio: float = 0.10,
    test_ratio: float = 0.20,
    scaler_type: ScalerType = "standard",
    imputation_method: ImputationMethod = "linear_bidirectional",
) -> PreparedSplits:
    """Load all 12 UCI Beijing PRSA CSVs, align chronologically, impute per split, and scale."""
    base_dir = Path(data_dir)
    if not base_dir.exists():
        raise FileNotFoundError(f"Data directory does not exist: {base_dir.resolve()}")

    feature_names = get_feature_names(humidity_feature)
    station_names = [s.name for s in BEIJING_STATIONS]

    station_frames: list[pd.DataFrame] = []
    common_index: pd.DatetimeIndex | None = None

    for station in BEIJING_STATIONS:
        csv_path = _resolve_station_csv(base_dir, station.csv_filename)
        df = pd.read_csv(csv_path)

        required_time_cols = {"year", "month", "day", "hour"}
        if not required_time_cols.issubset(df.columns):
            raise ValueError(f"CSV '{csv_path.name}' missing time columns {required_time_cols}")

        dt_index = pd.to_datetime(df[["year", "month", "day", "hour"]])
        df = df.copy()
        df.index = dt_index
        df = df[~df.index.duplicated(keep="first")].sort_index()

        if humidity_feature == "RH":
            if "TEMP" not in df.columns or "DEWP" not in df.columns:
                raise ValueError(f"CSV '{csv_path.name}' requires TEMP and DEWP to compute RH.")
            df["RH"] = compute_relative_humidity(
                pd.to_numeric(df["TEMP"], errors="coerce"),
                pd.to_numeric(df["DEWP"], errors="coerce"),
            )

        missing_feats = [col for col in feature_names if col not in df.columns]
        if missing_feats:
            raise ValueError(f"CSV '{csv_path.name}' missing features: {missing_feats}")

        feat_df = df[feature_names].apply(pd.to_numeric, errors="coerce")
        station_frames.append(feat_df)
        common_index = feat_df.index if common_index is None else common_index.union(feat_df.index)

    assert common_index is not None
    common_index = common_index.sort_values()

    num_timesteps = len(common_index)
    num_stations = len(BEIJING_STATIONS)
    num_features = len(feature_names)
    raw_tensor = np.empty((num_timesteps, num_stations, num_features), dtype=np.float64)

    for s_idx, feat_df in enumerate(station_frames):
        aligned = feat_df.reindex(common_index)
        raw_tensor[:, s_idx, :] = aligned.to_numpy(dtype=np.float64)

    timestamps = common_index.to_numpy(dtype="datetime64[ns]")
    return prepare_splits_from_array(
        raw_data=raw_tensor,
        timestamps=timestamps,
        feature_names=feature_names,
        station_names=station_names,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        scaler_type=scaler_type,
        imputation_method=imputation_method,
    )
