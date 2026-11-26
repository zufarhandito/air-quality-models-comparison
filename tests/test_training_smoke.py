"""End-to-end training loop smoke tests matching Chauhan et al. (2026) exact configuration."""

import json

import pytest
import torch

from cist_gnn.data.dataset import create_dataloaders, generate_synthetic_beijing_data
from cist_gnn.data.stations import get_beijing_coordinates
from cist_gnn.graph.topology import build_station_graph
from cist_gnn.models.cist_gnn import CIST_GNN
from cist_gnn.training.trainer import BaselineTrainer, EarlyStopping
from cist_gnn.utils.leakage import verify_baseline_no_leakage
from cist_gnn.utils.seed import seed_everything


def test_early_stopping_trigger() -> None:
    es = EarlyStopping(patience=3)
    assert es.step(1.0) is True
    assert es.should_stop is False
    assert es.step(1.1) is False
    assert es.step(1.2) is False
    assert es.should_stop is False
    assert es.step(1.3) is False
    assert es.should_stop is True
    assert es.best_loss == 1.0


def test_end_to_end_training_smoke_paper_exact(tmp_path) -> None:
    seed_everything(42)

    splits = generate_synthetic_beijing_data(
        num_timesteps=220,
        humidity_feature="RH",
        scaler_type="standard",
        imputation_method="linear_bidirectional",
        seed=42,
    )
    assert all(verify_baseline_no_leakage(splits, lookback_window=12, forecast_horizon=1).values())

    edge_index, _, _ = build_station_graph(get_beijing_coordinates(), threshold_km=30.0)
    train_loader, val_loader, test_loader = create_dataloaders(
        splits, lookback_window=12, forecast_horizon=1, batch_size=32
    )

    model = CIST_GNN(
        num_features=9,
        hidden_dim=128,
        gru_units=128,
        gat_heads=4,
        gat_dropout=0.2,
        gat_add_self_loops=False,
        feature_attention_activation="softmax",
        prediction_head_type="linear",
        variant="full",
    )

    trainer = BaselineTrainer(
        model=model,
        edge_index=edge_index,
        scaler=splits.scaler,
        feature_names=splits.feature_names,
        station_names=splits.station_names,
        learning_rate=5e-4,
        weight_decay=1e-5,
        max_epochs=6,
        early_stopping_patience=20,
        device="cpu",
    )

    result = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        output_dir=tmp_path,
        verbose=False,
    )

    assert result.epochs_ran == 6
    assert result.history[-1]["train_loss"] < result.history[0]["train_loss"]
    assert result.checkpoint_path is not None and result.checkpoint_path.exists()

    metrics_json = json.loads((tmp_path / "test_metrics.json").read_text(encoding="utf-8"))
    attn_json = json.loads((tmp_path / "feature_attributions.json").read_text(encoding="utf-8"))
    assert set(metrics_json["overall_unscaled"].keys()) == {"mae", "rmse", "r2"}
    assert len(metrics_json["per_station_unscaled"]) == 12
    assert set(attn_json["global_mean"].keys()) == set(splits.feature_names)
    # Softmax feature attention weights must sum to ~1.0 (Chauhan et al., 2026 Fig. 7)
    assert sum(attn_json["global_mean"].values()) == pytest.approx(1.0, abs=1e-4)

    ckpt = torch.load(result.checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
