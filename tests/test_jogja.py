"""Unit tests for Yogyakarta 3-station topology, scraped CSV loader, and zero-shot preprocessing."""

import numpy as np
import pandas as pd
import pytest

from cist_gnn.data.jogja import (
    load_jogja_raw_tensor,
    prepare_jogja_for_zeroshot,
    prepare_jogja_splits,
)
from cist_gnn.data.preprocessing import TrainOnlyStandardScaler
from cist_gnn.data.stations import JOGJA_STATIONS, get_jogja_coordinates
from cist_gnn.graph.topology import build_station_graph
from cist_gnn.utils.leakage import verify_baseline_no_leakage


def test_jogja_station_graph_complete_under_30km() -> None:
    coords = get_jogja_coordinates()
    edge_index, adj, dist = build_station_graph(coords, threshold_km=30.0, add_self_loops=True)

    assert adj.shape == (3, 3)
    # All 3 Yogyakarta stations are within 20 km of each other -> 9 directed edges incl. self-loops
    assert edge_index.shape == (2, 9)
    assert dist[0, 1] == pytest.approx(4.36, abs=0.1)
    assert dist[1, 2] == pytest.approx(14.72, abs=0.1)
    assert dist[0, 2] == pytest.approx(17.22, abs=0.1)


def test_jogja_loader_and_zeroshot_preparation(tmp_path) -> None:
    obs_dir = tmp_path / "01_pm25_observed"
    obs_dir.mkdir(parents=True)

    hours = pd.date_range("2026-11-25 00:00:00", periods=60, freq="h", tz="UTC")
    for idx, st in enumerate(JOGJA_STATIONS):
        df = pd.DataFrame(
            {
                "interval_start_utc": hours.strftime("%Y-%m-%d %H:%M:%S+00:00"),
                "pm25_ugm3": 15.0 + idx + np.linspace(0.0, 5.0, len(hours)),
                "temperature_source": 26.0 + np.sin(np.arange(len(hours)) / 4.0),
                "humidity_source": 80.0 - np.sin(np.arange(len(hours)) / 4.0) * 5.0,
                "wind_speed_source": 7.2,  # 7.2 km/h == 2.0 m/s
            }
        )
        df.to_csv(obs_dir / st.csv_filename, index=False)

    raw_ds = load_jogja_raw_tensor(tmp_path)
    assert raw_ds.raw_data.shape == (60, 3, 9)
    assert raw_ds.observed_features == ["PM2.5", "TEMP", "RH", "WSPM"]
    assert raw_ds.unobserved_features == ["PM10", "NO2", "CO", "SO2", "O3"]
    # Wind speed km/h -> m/s conversion check
    assert np.allclose(raw_ds.raw_data[:, :, 8], 2.0, atol=1e-5)

    # Zero-shot with mock Beijing scaler: unobserved channels become 0.0 in Z-score space
    mock_beijing = TrainOnlyStandardScaler().fit(
        np.random.default_rng(0).normal(50.0, 10.0, size=(50, 12, 9))
    )
    norm_zs, _ = prepare_jogja_for_zeroshot(tmp_path, mock_beijing)
    assert norm_zs.shape == (60, 3, 9)
    assert np.isfinite(norm_zs).all()
    for unobs_idx in (1, 2, 3, 4, 5):
        assert np.allclose(norm_zs[:, :, unobs_idx], 0.0, atol=1e-5)

    # Chronological splits + leakage verification
    splits, _ = prepare_jogja_splits(tmp_path)
    assert all(verify_baseline_no_leakage(splits, lookback_window=6, forecast_horizon=1).values())
