"""Unit tests for preprocessing, Z-score/MinMax scaling, imputation, metrics, and anti-leakage."""

import numpy as np
import pandas as pd
import pytest

from cist_gnn.data.dataset import (
    SlidingWindowSpatioTemporalDataset,
    generate_synthetic_beijing_data,
)
from cist_gnn.data.preprocessing import (
    TrainOnlyMinMaxScaler,
    TrainOnlyStandardScaler,
    chronological_split,
    compute_relative_humidity,
    get_feature_names,
    impute_causal,
    impute_linear_bidirectional,
    prepare_beijing_splits,
    prepare_splits_from_array,
)
from cist_gnn.data.stations import BEIJING_STATIONS
from cist_gnn.training.metrics import compute_per_station_metrics, compute_regression_metrics
from cist_gnn.utils.leakage import verify_baseline_no_leakage


def test_feature_names_fig7_order_and_configurable_humidity() -> None:
    assert get_feature_names("RH") == [
        "PM2.5", "PM10", "NO2", "CO", "SO2", "O3", "TEMP", "RH", "WSPM"
    ]
    assert get_feature_names("DEWP")[7] == "DEWP"
    assert get_feature_names("PRES")[7] == "PRES"


def test_relative_humidity_magnus_formula() -> None:
    rh = compute_relative_humidity(np.array([20.0, 25.0, np.nan]), np.array([20.0, 15.0, 10.0]))
    assert rh[0] == pytest.approx(100.0, abs=1e-3)
    assert 50.0 < rh[1] < 58.0
    assert np.isnan(rh[2])


def test_paper_linear_bidirectional_imputation() -> None:
    """Chauhan et al. (2026) Sec 4.2: linear interpolation with bidirectional boundary fill."""
    df = pd.DataFrame({"PM2.5": [np.nan, 10.0, np.nan, 20.0, np.nan]})
    filled = impute_linear_bidirectional(df)
    assert filled["PM2.5"].tolist() == pytest.approx([10.0, 10.0, 15.0, 20.0, 20.0])


def test_per_split_imputation_prevents_cross_split_leakage() -> None:
    """A NaN at the last train step must NEVER be interpolated using validation values."""
    T, N, F = 200, 12, 9
    raw = np.ones((T, N, F), dtype=np.float32) * 10.0
    raw[139, 0, 0] = np.nan       # Last timestep of train split [0..139]
    raw[140:, :, :] = 1000.0      # Huge jump starting at val split [140..159]

    timestamps = np.arange(
        np.datetime64("2020-01-01T00:00"),
        np.datetime64("2020-01-01T00:00") + np.timedelta64(T, "h"),
        np.timedelta64(1, "h"),
    )

    splits = prepare_splits_from_array(
        raw_data=raw,
        timestamps=timestamps,
        feature_names=get_feature_names("RH"),
        station_names=[s.name for s in BEIJING_STATIONS],
        scaler_type="standard",
        imputation_method="linear_bidirectional",
    )

    # Because train is imputed strictly inside [0..139], train[139, 0, 0] becomes 10.0 (not 505.0!)
    assert isinstance(splits.scaler, TrainOnlyStandardScaler)
    assert splits.scaler.mean is not None
    assert splits.scaler.mean[0] == pytest.approx(10.0, abs=1e-4)
    assert all(verify_baseline_no_leakage(splits, lookback_window=12, forecast_horizon=1).values())


def test_causal_imputation_never_backfills_future() -> None:
    df = pd.DataFrame({"PM2.5": [np.nan, 10.0, np.nan, np.nan, 999.0]})
    filled = impute_causal(df)
    assert np.isnan(filled.iloc[0, 0])
    assert filled.iloc[2, 0] == pytest.approx(10.0)
    assert filled.iloc[3, 0] == pytest.approx(10.0)
    assert filled.iloc[4, 0] == pytest.approx(999.0)


def test_standard_scaler_fit_strictly_on_training_split() -> None:
    """Chauhan et al. (2026) Sec 4.2: Z-score mean/std fit strictly on training split."""
    T, N, F = 200, 12, 9
    raw = np.ones((T, N, F), dtype=np.float32)
    train_vals = np.linspace(10.0, 20.0, 140, dtype=np.float32)
    raw[:140] = train_vals[:, None, None]
    raw[140:160] = 25.0
    raw[160:] = 500.0  # Extreme test outlier must NOT affect train mean/std

    timestamps = np.arange(
        np.datetime64("2020-01-01T00:00"),
        np.datetime64("2020-01-01T00:00") + np.timedelta64(T, "h"),
        np.timedelta64(1, "h"),
    )

    splits = prepare_splits_from_array(
        raw_data=raw,
        timestamps=timestamps,
        feature_names=get_feature_names("RH"),
        station_names=[s.name for s in BEIJING_STATIONS],
        scaler_type="standard",
    )

    assert isinstance(splits.scaler, TrainOnlyStandardScaler)
    assert splits.scaler.mean is not None and splits.scaler.std is not None
    assert np.allclose(splits.scaler.mean, float(train_vals.mean()), atol=1e-4)
    assert np.allclose(splits.scaler.std, float(train_vals.std()), atol=1e-4)

    # Inverse transform recovers original test PM2.5 = 500.0
    recovered = splits.scaler.inverse_transform_target(splits.test_data[:, :, 0])
    assert np.allclose(recovered, 500.0, atol=1e-3)
    assert all(verify_baseline_no_leakage(splits, lookback_window=12, forecast_horizon=1).values())


def test_minmax_scaler_optional_fit_strictly_on_training_split() -> None:
    T, N, F = 200, 12, 9
    raw = np.ones((T, N, F), dtype=np.float32)
    raw[:140] = np.linspace(10.0, 20.0, 140, dtype=np.float32)[:, None, None]
    raw[140:160] = 25.0
    raw[160:] = 500.0

    timestamps = np.arange(
        np.datetime64("2020-01-01T00:00"),
        np.datetime64("2020-01-01T00:00") + np.timedelta64(T, "h"),
        np.timedelta64(1, "h"),
    )

    splits = prepare_splits_from_array(
        raw_data=raw,
        timestamps=timestamps,
        feature_names=get_feature_names("DEWP"),
        station_names=[s.name for s in BEIJING_STATIONS],
        scaler_type="minmax",
        imputation_method="causal_ffill",
    )

    assert isinstance(splits.scaler, TrainOnlyMinMaxScaler)
    assert splits.scaler.data_min is not None and splits.scaler.data_max is not None
    assert np.allclose(splits.scaler.data_min, 10.0, atol=1e-5)
    assert np.allclose(splits.scaler.data_max, 20.0, atol=1e-5)
    assert splits.test_data.max() > 10.0
    assert all(verify_baseline_no_leakage(splits, lookback_window=12, forecast_horizon=1).values())


def test_leakage_checker_detects_violations() -> None:
    splits = generate_synthetic_beijing_data(num_timesteps=200, seed=123)
    assert all(verify_baseline_no_leakage(splits).values())

    splits.scaler.fitted_on_timesteps = 200
    with pytest.raises(AssertionError, match="fitted_on_timesteps"):
        verify_baseline_no_leakage(splits)


def test_sliding_window_target_isolation() -> None:
    T, N, F = 30, 4, 9
    data = np.broadcast_to(np.arange(T, dtype=np.float32)[:, None, None], (T, N, F)).copy()
    ds = SlidingWindowSpatioTemporalDataset(data, lookback_window=12, forecast_horizon=1)

    assert len(ds) == T - 12 - 1 + 1
    x0, y0 = ds[0]
    assert x0.shape == (N, 12, F)
    assert y0.shape == (N, 1)
    assert float(x0.max()) == pytest.approx(11.0)
    assert float(y0.min()) == pytest.approx(12.0)


def test_csv_loader_roundtrip_all_humidity_modes(tmp_path) -> None:
    T = 100
    dates = pd.date_range("2013-03-01 00:00:00", periods=T, freq="h")
    rng = np.random.default_rng(7)

    for s_idx, station in enumerate(BEIJING_STATIONS):
        df = pd.DataFrame(
            {
                "No": np.arange(1, T + 1),
                "year": dates.year,
                "month": dates.month,
                "day": dates.day,
                "hour": dates.hour,
                "PM2.5": 40.0 + s_idx + rng.normal(0, 5, T),
                "PM10": 60.0 + s_idx + rng.normal(0, 5, T),
                "SO2": 10.0 + rng.uniform(0, 5, T),
                "NO2": 30.0 + rng.uniform(0, 5, T),
                "CO": 500.0 + rng.uniform(0, 50, T),
                "O3": 45.0 + rng.uniform(0, 5, T),
                "TEMP": 15.0 + rng.uniform(-3, 3, T),
                "PRES": 1012.0 + rng.uniform(-5, 5, T),
                "DEWP": 8.0 + rng.uniform(-2, 2, T),
                "RAIN": 0.0,
                "wd": "NW",
                "WSPM": 2.0 + rng.uniform(0, 2, T),
                "station": station.name,
            }
        )
        if s_idx == 0:
            df.loc[0, "PM2.5"] = np.nan
            df.loc[5, "CO"] = np.nan
        df.to_csv(tmp_path / station.csv_filename, index=False)

    for mode in ("RH", "DEWP", "PRES"):
        splits = prepare_beijing_splits(tmp_path, humidity_feature=mode)
        assert splits.feature_names[7] == mode
        # With paper linear_bidirectional imputation, all 100 rows are preserved (70 / 10 / 20)
        assert (len(splits.train_data), len(splits.val_data), len(splits.test_data)) == (70, 10, 20)
        assert all(verify_baseline_no_leakage(splits, lookback_window=4, forecast_horizon=1).values())


def test_unscaled_metrics_exact_values() -> None:
    y_true = np.array([10.0, 20.0, 30.0, 40.0])
    y_pred = np.array([12.0, 18.0, 33.0, 37.0])
    m = compute_regression_metrics(y_true, y_pred)

    assert m["mae"] == pytest.approx(2.5)
    assert m["rmse"] == pytest.approx(np.sqrt(6.5))
    assert m["r2"] == pytest.approx(0.948)

    per_station = compute_per_station_metrics(
        y_true.reshape(2, 2, 1), y_pred.reshape(2, 2, 1), ["S1", "S2"]
    )
    assert set(per_station.keys()) == {"S1", "S2"}


def test_chronological_split_sizes() -> None:
    data = np.zeros((100, 12, 9), dtype=np.float32)
    ts = np.arange(100)
    (tr, _), (va, _), (te, _) = chronological_split(data, ts, 0.70, 0.10, 0.20)
    assert (len(tr), len(va), len(te)) == (70, 10, 20)
    scaler = TrainOnlyStandardScaler().fit(tr)
    assert scaler.inverse_transform_target(np.zeros((2, 12, 1))).shape == (2, 12, 1)
