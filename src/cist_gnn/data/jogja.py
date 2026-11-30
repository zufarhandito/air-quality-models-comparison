"""Loader and preprocessing utilities for the scraped Yogyakarta 3-station air quality dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cist_gnn.config import ImputationMethod, ScalerType
from cist_gnn.data.preprocessing import (
    PreparedSplits,
    TrainOnlyMinMaxScaler,
    TrainOnlyStandardScaler,
    get_feature_names,
    impute_linear_bidirectional,
    prepare_splits_from_array,
)
from cist_gnn.data.stations import JOGJA_STATIONS, get_jogja_station_names

# Observed channels in IQAir Jogja scraped CSVs (wind_speed_source is in km/h -> converted to m/s)
JOGJA_OBSERVED_FEATURES: tuple[str, ...] = ("PM2.5", "TEMP", "RH", "WSPM")
JOGJA_UNOBSERVED_FEATURES: tuple[str, ...] = ("PM10", "NO2", "CO", "SO2", "O3")


@dataclass
class JogjaRawDataset:
    """Aligned hourly Yogyakarta 3-station tensor mapped to the 9-feature CIST-GNN schema."""

    raw_data: np.ndarray          # [T, 3, 9] float64 (NaN where missing / unobserved)
    timestamps_utc: np.ndarray    # [T] datetime64[ns]
    timestamps_wib: list[str]     # [T] ISO-8601 +07:00 strings for display
    feature_names: list[str]      # 9 Beijing-compatible features
    station_names: list[str]      # 3 Yogyakarta stations
    observed_features: list[str]
    unobserved_features: list[str]
    per_station_raw_counts: dict[str, int]


def _resolve_observed_dir(scrapped_dir: str | Path) -> Path:
    base = Path(scrapped_dir)
    sub = base / "01_pm25_observed"
    if sub.exists():
        return sub
    if base.exists():
        return base
    raise FileNotFoundError(f"Yogyakarta scrapped directory not found: {base.resolve()}")


def load_jogja_raw_tensor(scrapped_dir: str | Path = "data/scrapped") -> JogjaRawDataset:
    """Load the 3 Yogyakarta IQAir CSVs and align them onto a continuous hourly UTC timeline.

    Channel mapping to Beijing 9-feature order (PM2.5, PM10, NO2, CO, SO2, O3, TEMP, RH, WSPM):
      - PM2.5 <- pm25_ugm3 (ug/m^3)
      - TEMP  <- temperature_source (degC)
      - RH    <- humidity_source (%)
      - WSPM  <- wind_speed_source / 3.6 (km/h converted to m/s to match UCI Beijing WSPM)
      - PM10, NO2, CO, SO2, O3 <- pm10/no2/co/so2/o3_concentration if present (NaN when sensor absent)
    """
    obs_dir = _resolve_observed_dir(scrapped_dir)
    feature_names = get_feature_names("RH")
    station_names = get_jogja_station_names()

    station_frames: list[pd.DataFrame] = []
    per_station_counts: dict[str, int] = {}
    start_times: list[pd.Timestamp] = []
    end_times: list[pd.Timestamp] = []

    for station in JOGJA_STATIONS:
        csv_path = obs_dir / station.csv_filename
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Missing Yogyakarta station CSV '{station.csv_filename}' in '{obs_dir.resolve()}'."
            )
        df = pd.read_csv(csv_path)
        if "interval_start_utc" not in df.columns:
            raise ValueError(f"CSV '{csv_path.name}' missing 'interval_start_utc' column.")

        ts = pd.to_datetime(df["interval_start_utc"], utc=True)
        df = df.copy()
        df.index = ts
        df = df[~df.index.duplicated(keep="last")].sort_index()
        per_station_counts[station.name] = int(len(df))
        start_times.append(df.index.min())
        end_times.append(df.index.max())

        mapped = pd.DataFrame(index=df.index)
        mapped["PM2.5"] = pd.to_numeric(df.get("pm25_ugm3"), errors="coerce")
        mapped["PM10"] = pd.to_numeric(df.get("pm10_concentration"), errors="coerce")
        mapped["NO2"] = pd.to_numeric(df.get("no2_concentration"), errors="coerce")
        mapped["CO"] = pd.to_numeric(df.get("co_concentration"), errors="coerce")
        mapped["SO2"] = pd.to_numeric(df.get("so2_concentration"), errors="coerce")
        mapped["O3"] = pd.to_numeric(df.get("o3_concentration"), errors="coerce")
        mapped["TEMP"] = pd.to_numeric(df.get("temperature_source"), errors="coerce")
        mapped["RH"] = pd.to_numeric(df.get("humidity_source"), errors="coerce")
        # IQAir wind_speed_source is in km/h -> divide by 3.6 to match Beijing WSPM (m/s)
        ws_kmh = pd.to_numeric(df.get("wind_speed_source"), errors="coerce")
        mapped["WSPM"] = ws_kmh / 3.6

        station_frames.append(mapped[feature_names])

    # Common overlapping continuous hourly span across all 3 stations
    common_start = max(start_times)
    common_end = min(end_times)
    if common_end <= common_start:
        raise ValueError(
            f"No overlapping time window across Yogyakarta stations: {common_start} -> {common_end}"
        )
    hourly_index = pd.date_range(common_start, common_end, freq="h", tz="UTC")

    t_len = len(hourly_index)
    n_stations = len(JOGJA_STATIONS)
    n_features = len(feature_names)
    raw_tensor = np.full((t_len, n_stations, n_features), np.nan, dtype=np.float64)

    for s_idx, feat_df in enumerate(station_frames):
        aligned = feat_df.reindex(hourly_index)
        raw_tensor[:, s_idx, :] = aligned.to_numpy(dtype=np.float64)

    observed_feats = [
        fname for f_idx, fname in enumerate(feature_names) if np.isfinite(raw_tensor[:, :, f_idx]).any()
    ]
    unobserved_feats = [fname for fname in feature_names if fname not in observed_feats]

    timestamps_utc = hourly_index.tz_convert(None).to_numpy(dtype="datetime64[ns]")
    timestamps_wib = [
        ts.tz_convert("Asia/Jakarta").strftime("%Y-%m-%d %H:%M WIB") for ts in hourly_index
    ]

    return JogjaRawDataset(
        raw_data=raw_tensor,
        timestamps_utc=timestamps_utc,
        timestamps_wib=timestamps_wib,
        feature_names=feature_names,
        station_names=station_names,
        observed_features=observed_feats,
        unobserved_features=unobserved_feats,
        per_station_raw_counts=per_station_counts,
    )


def scaler_from_checkpoint_dict(scaler_dict: dict[str, Any]) -> TrainOnlyStandardScaler | TrainOnlyMinMaxScaler:
    """Reconstruct a fitted TrainOnlyStandardScaler or TrainOnlyMinMaxScaler from checkpoint metadata."""
    stype = scaler_dict.get("type", "standard")
    target_idx = int(scaler_dict.get("target_index", 0))
    if stype == "standard":
        sc = TrainOnlyStandardScaler(target_index=target_idx)
        sc.mean = np.asarray(scaler_dict["mean"], dtype=np.float64)
        sc.std = np.asarray(scaler_dict["std"], dtype=np.float64)
        sc.is_fitted = True
        sc.fitted_on_timesteps = int(scaler_dict.get("fitted_on_timesteps", 0))
        return sc
    if stype == "minmax":
        sc_mm = TrainOnlyMinMaxScaler(target_index=target_idx)
        sc_mm.data_min = np.asarray(scaler_dict["data_min"], dtype=np.float64)
        sc_mm.data_max = np.asarray(scaler_dict["data_max"], dtype=np.float64)
        span = sc_mm.data_max - sc_mm.data_min
        sc_mm.scale_ = np.where(span < sc_mm.eps, 1.0, span)
        sc_mm.is_fitted = True
        sc_mm.fitted_on_timesteps = int(scaler_dict.get("fitted_on_timesteps", 0))
        return sc_mm
    raise ValueError(f"Unsupported checkpoint scaler type: {stype!r}")


def prepare_jogja_for_zeroshot(
    scrapped_dir: str | Path,
    beijing_scaler: TrainOnlyStandardScaler | TrainOnlyMinMaxScaler,
) -> tuple[np.ndarray, JogjaRawDataset]:
    """Prepare normalized [T, 3, 9] Jogja tensor using a frozen Beijing training scaler.

    For channels completely absent in Jogja (PM10, NO2, CO, SO2, O3), substitutes the
    Beijing training neutral mean (0.0 in Z-score space) so the frozen model receives
    neutral baseline inputs without leaking Jogja statistics.
    """
    raw_ds = load_jogja_raw_tensor(scrapped_dir)
    filled = raw_ds.raw_data.copy()

    # Interpolate hourly gaps per station for observed channels
    for s_idx in range(filled.shape[1]):
        df = pd.DataFrame(filled[:, s_idx, :], columns=raw_ds.feature_names)
        filled[:, s_idx, :] = impute_linear_bidirectional(df).to_numpy(dtype=np.float64)

    # Neutral fill for unobserved channels using Beijing training mean (or midpoint for MinMax)
    if isinstance(beijing_scaler, TrainOnlyStandardScaler):
        assert beijing_scaler.mean is not None
        neutral_vals = beijing_scaler.mean
    else:
        assert beijing_scaler.data_min is not None and beijing_scaler.data_max is not None
        neutral_vals = 0.5 * (beijing_scaler.data_min + beijing_scaler.data_max)

    nan_mask = ~np.isfinite(filled)
    if nan_mask.any():
        filled[nan_mask] = np.broadcast_to(neutral_vals[None, None, :], filled.shape)[nan_mask]

    norm_data = beijing_scaler.transform(filled)
    return norm_data, raw_ds


def prepare_jogja_splits(
    scrapped_dir: str | Path = "data/scrapped",
    train_ratio: float = 0.65,
    val_ratio: float = 0.15,
    test_ratio: float = 0.20,
    scaler_type: ScalerType = "standard",
    imputation_method: ImputationMethod = "linear_bidirectional",
) -> tuple[PreparedSplits, JogjaRawDataset]:
    """Chronologically split, per-split impute, and train-only scale the Yogyakarta dataset."""
    raw_ds = load_jogja_raw_tensor(scrapped_dir)
    splits = prepare_splits_from_array(
        raw_data=raw_ds.raw_data,
        timestamps=raw_ds.timestamps_utc,
        feature_names=raw_ds.feature_names,
        station_names=raw_ds.station_names,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        scaler_type=scaler_type,
        imputation_method=imputation_method,
    )
    return splits, raw_ds
