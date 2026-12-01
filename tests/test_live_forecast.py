"""Tests for dual-layout Jogja loader, scaler serialization, and live operational forecasting."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cist_gnn.data.jogja_fusion import (
    CALENDAR_FEATURE_NAMES,
    FUTURE_SCALE_INDICES,
    FUTURE_WEATHER_FEATURE_NAMES,
    HIST_FEATURE_NAMES,
    HIST_SCALE_INDICES,
    STATION_ID_ORDER,
    FeatureBlockScaler,
    prepare_jogja_live_inputs,
)
from cist_gnn.graph.topology import build_gaussian_distance_weights
from cist_gnn.data.stations import get_jogja_coordinates, get_jogja_station_names
from cist_gnn.models.thesis_models import build_bab3_model


def _make_synthetic_vps_data(base_dir: Path, n_hours: int = 40) -> None:
    """Create synthetic live data matching VPS `/home/iqair/iqair-collector/data` layout."""
    base_dir.mkdir(parents=True, exist_ok=True)
    om_dir = base_dir / "weather_forecast" / "open_meteo" / "2026-12"
    om_dir.mkdir(parents=True, exist_ok=True)

    times = pd.date_range("2026-12-01 00:00:00+00:00", periods=n_hours, freq="h")
    rng = np.random.default_rng(42)

    for sid in STATION_ID_ORDER:
        rows = []
        for idx, ts in enumerate(times):
            rows.append(
                {
                    "station_id": sid,
                    "interval_start_utc": ts.isoformat(),
                    "pm25_ugm3": float(15.0 + 3.0 * np.sin(idx / 4.0) + rng.normal(0, 0.5)),
                    "estimated": False,
                    "observed": True,
                    "quality_flags": "[]",
                    "temperature_source": float(27.0 + np.cos(idx / 6.0)),
                    "humidity_source": float(78.0 + np.sin(idx / 6.0)),
                    "pressure_source": 1012.0,
                    "wind_speed_source": 10.8,  # km/h -> 3.0 m/s
                    "wind_direction_source": 180.0,
                }
            )
        pd.DataFrame(rows).to_csv(base_dir / f"{sid}.csv", index=False)

    # Create Open-Meteo forecasts issued at the last two observation hours covering +1..+24h
    om_rows = []
    for issue_t in (times[-2], times[-1]):
        for sid in STATION_ID_ORDER:
            for lead in range(0, 25):
                valid_t = issue_t + pd.Timedelta(hours=lead)
                om_rows.append(
                    {
                        "station_id": sid,
                        "issue_hour_utc": issue_t.isoformat(),
                        "forecast_issued_at_utc": (issue_t + pd.Timedelta(minutes=2)).isoformat(),
                        "forecast_valid_utc": valid_t.isoformat(),
                        "lead_time_hours": lead,
                        "temperature_2m_c": 26.5,
                        "relative_humidity_2m_pct": 80.0,
                        "precipitation_mm": 0.2 if lead % 6 == 0 else 0.0,
                        "rain_mm": 0.2 if lead % 6 == 0 else 0.0,
                        "precipitation_probability_pct": 40.0,
                        "wind_speed_10m_ms": 2.5,
                        "wind_direction_10m_deg": 200.0,
                        "surface_pressure_hpa": 1010.0,
                        "cloud_cover_pct": 60.0,
                    }
                )
    pd.DataFrame(om_rows).to_csv(om_dir / "open_meteo_2026-12-01.csv", index=False)


def test_feature_block_scaler_roundtrip() -> None:
    arr = np.random.default_rng(7).normal(loc=20.0, scale=5.0, size=(10, 3, len(HIST_FEATURE_NAMES)))
    scaler = FeatureBlockScaler(HIST_SCALE_INDICES).fit(arr)
    restored = FeatureBlockScaler.from_dict(scaler.to_dict())
    np.testing.assert_allclose(scaler.transform(arr), restored.transform(arr), rtol=1e-6, atol=1e-6)


def test_vps_layout_live_forecast_end_to_end(tmp_path: Path) -> None:
    data_dir = tmp_path / "vps_data"
    ckpt_dir = tmp_path / "checkpoints"
    out_dir = tmp_path / "live_out"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _make_synthetic_vps_data(data_dir, n_hours=36)

    live_inputs = prepare_jogja_live_inputs(
        data_dir=data_dir,
        horizons=[1, 6],
        lookback_window=12,
        weather_provider="open_meteo",
    )
    assert live_inputs.x_hist_raw.shape == (3, 12, len(HIST_FEATURE_NAMES))
    assert set(live_inputs.future_by_horizon.keys()) == {1, 6}

    # Build & save lightweight B5_CIST_Gauss_Gated checkpoints for h=1 and h=6
    coords = get_jogja_coordinates()
    gauss_weights, _, sigma_km = build_gaussian_distance_weights(coords, add_self_loops=True)
    hist_scaler = FeatureBlockScaler(HIST_SCALE_INDICES).fit(live_inputs.x_hist_raw[None, ...])
    fut_scaler = FeatureBlockScaler(FUTURE_SCALE_INDICES).fit(
        np.asarray(live_inputs.future_by_horizon[1]["w_future_raw"])[None, ...]
    )

    model_kwargs = {
        "num_stations": 3,
        "num_hist_features": len(HIST_FEATURE_NAMES),
        "num_future_features": len(FUTURE_WEATHER_FEATURE_NAMES),
        "num_calendar_features": len(CALENDAR_FEATURE_NAMES),
        "hidden_dim": 16,
        "gat_heads": 2,
        "dropout": 0.1,
    }
    for h in (1, 6):
        m = build_bab3_model("B5_CIST_Gauss_Gated", **model_kwargs)
        ckpt = {
            "model_key": "B5_CIST_Gauss_Gated",
            "label": "B5+: CIST-GNN Gaussian + Gated",
            "horizon": h,
            "lookback_window": 12,
            "weather_provider": "open_meteo",
            "model_kwargs": model_kwargs,
            "seeds": [42, 43],
            "seed_states": [m.state_dict(), m.state_dict()],
            "hist_scaler": hist_scaler.to_dict(),
            "future_scaler": fut_scaler.to_dict(),
            "graph_mode": "gaussian_gat",
            "adj_weights": gauss_weights.tolist(),
            "gaussian_sigma_km": float(sigma_km),
            "station_names": get_jogja_station_names(),
            "hist_feature_names": list(HIST_FEATURE_NAMES),
            "future_feature_names": list(FUTURE_WEATHER_FEATURE_NAMES),
            "calendar_feature_names": list(CALENDAR_FEATURE_NAMES),
            "train_time_range_wib": "test",
            "test_metrics": {"mae_mean": 5.0},
        }
        torch.save(ckpt, ckpt_dir / f"B5_CIST_Gauss_Gated_h{h}.pt")

    # Import script helper directly
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(scripts_dir))
    import predict_jogja_live as live_mod

    payload = live_mod.run_live_forecast(
        data_dir=data_dir,
        checkpoint_dir=ckpt_dir,
        output_dir=out_dir,
        model_key="B5_CIST_Gauss_Gated",
    )

    assert (out_dir / "latest_forecast.json").exists()
    assert (out_dir / "forecast_history.jsonl").exists()
    loaded = json.loads((out_dir / "latest_forecast.json").read_text(encoding="utf-8"))
    assert loaded["dataset"] == "jogja_live"
    assert set(loaded["forecasts"].keys()) == {"1", "6"}
    for h_str in ("1", "6"):
        interp = loaded["forecasts"][h_str]["interpretability"]
        assert 0.0 <= interp["fusion_gate_mean"] <= 1.0
        assert np.asarray(interp["spatial_attention_3x3"]).shape == (3, 3)
        assert abs(sum(interp["feature_attention"].values()) - 1.0) < 1e-2
        for sname in get_jogja_station_names():
            assert loaded["forecasts"][h_str]["predictions"][sname]["pm25_pred"] >= 0.0
