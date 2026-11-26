"""Unit tests for publication-grade PNG figure generation (Fig. 1, 5, 6, 7)."""

import json

import numpy as np

from cist_gnn.data.stations import get_beijing_station_names
from cist_gnn.visualization.plots import generate_all_figures


def test_generate_all_figures_creates_all_four_pngs(tmp_path) -> None:
    station_names = get_beijing_station_names()
    feature_names = ["PM2.5", "PM10", "NO2", "CO", "SO2", "O3", "TEMP", "RH", "WSPM"]

    # Create mock run artifacts
    history = [
        {
            "epoch": float(e),
            "train_loss": 1.0 / e,
            "val_loss": 1.1 / e,
            "val_rmse": float(np.sqrt(1.1 / e)),
            "val_mae": 0.8 / e,
        }
        for e in range(1, 6)
    ]
    (tmp_path / "history.json").write_text(json.dumps(history), encoding="utf-8")
    (tmp_path / "run_metadata.json").write_text(
        json.dumps({"best_epoch": 5, "distance_threshold_km": 30.0}), encoding="utf-8"
    )
    (tmp_path / "feature_attributions.json").write_text(
        json.dumps({"global_mean": {f: 1.0 / len(feature_names) for f in feature_names}}),
        encoding="utf-8",
    )

    rng = np.random.default_rng(0)
    y_true = rng.uniform(10.0, 120.0, size=(250, len(station_names))).astype(np.float32)
    y_pred = y_true + rng.normal(0.0, 5.0, size=y_true.shape).astype(np.float32)
    np.savez_compressed(
        tmp_path / "test_predictions.npz",
        y_true=y_true,
        y_pred=y_pred,
        station_names=np.array(station_names),
        feature_names=np.array(feature_names),
    )

    paths = generate_all_figures(tmp_path, station_index=0, num_steps=200, dpi=100)
    assert set(paths.keys()) == {
        "fig1_station_graph",
        "fig5_training_convergence",
        "fig6_prediction_vs_actual",
        "fig7_feature_importance",
    }
    for key, png_path in paths.items():
        assert png_path.exists(), f"Missing PNG for {key}"
        assert png_path.stat().st_size > 5_000, f"PNG too small for {key}"
