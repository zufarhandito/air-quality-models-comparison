"""Unit tests for BAB 3 models (Gaussian GAT, Gated Fusion, H1/H2 baselines), DM/FDR stats, and as-of join."""

import numpy as np
import pytest
import torch

from cist_gnn.data.jogja_fusion import prepare_jogja_fusion_data
from cist_gnn.data.stations import get_jogja_coordinates
from cist_gnn.graph.topology import build_gaussian_distance_weights
from cist_gnn.models.thesis_models import (
    BAB3_MODEL_SPECS,
    build_bab3_model,
    count_trainable_parameters,
)
from cist_gnn.training.stats import benjamini_hochberg_fdr, diebold_mariano_test


def test_gaussian_distance_kernel_prior_ordering() -> None:
    coords = get_jogja_coordinates()
    weights, dist, sigma = build_gaussian_distance_weights(coords, add_self_loops=True)
    assert weights.shape == (3, 3)
    assert np.allclose(np.diag(weights), 1.0)
    # Closest pair (BMKG Sleman <-> DTETI UGM, 4.36 km) must have strictly higher prior than farther pairs
    assert weights[0, 1] > weights[1, 2] > weights[0, 2]
    assert sigma == pytest.approx(dist[1, 2], abs=0.05)


@pytest.mark.parametrize("model_key", list(BAB3_MODEL_SPECS.keys()))
def test_all_bab3_models_forward_backward_and_diagnostics(model_key: str) -> None:
    torch.manual_seed(0)
    B, N, L, F_h, F_w, F_c = 4, 3, 12, 10, 15, 6
    x_h = torch.randn(B, N, L, F_h)
    w_f = torch.randn(B, N, F_w)
    c_cal = torch.randn(B, N, F_c)
    y = torch.randn(B, N, 1)

    weights, _, _ = build_gaussian_distance_weights(get_jogja_coordinates(), add_self_loops=True)
    adj = torch.from_numpy(weights)

    model = build_bab3_model(
        model_key=model_key,
        num_stations=N,
        num_hist_features=F_h,
        num_future_features=F_w,
        num_calendar_features=F_c,
        hidden_dim=16,
        gat_heads=2,
        dropout=0.1,
    )
    assert count_trainable_parameters(model) > 0

    preds, diag = model(x_h, w_f, c_cal, adj)
    assert preds.shape == (B, N, 1)
    assert torch.isfinite(preds).all()

    spec = BAB3_MODEL_SPECS[model_key]
    if spec["fusion"] == "gated":
        assert diag["fusion_gate"] is not None
        assert torch.all((diag["fusion_gate"] >= 0.0) & (diag["fusion_gate"] <= 1.0))
    if spec["graph"] in ("binary_k3", "gaussian_gat"):
        assert diag["spatial_attn"] is not None
        assert diag["spatial_attn"].shape == (B, L, N, N)
        assert torch.allclose(diag["spatial_attn"].sum(dim=-1), torch.ones(B, L, N), atol=1e-5)

    loss = torch.nn.functional.mse_loss(preds, y)
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"[{model_key}] missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"[{model_key}] non-finite grad for {name}"


def test_diebold_mariano_and_bh_fdr() -> None:
    rng = np.random.default_rng(42)
    y_true = rng.normal(20.0, 5.0, size=(60, 3))
    pred_good = y_true + rng.normal(0.0, 1.0, size=(60, 3))
    pred_bad = y_true + rng.normal(0.0, 4.0, size=(60, 3))

    res = diebold_mariano_test(y_true, pred_good, pred_bad, horizon=3, loss="mae")
    assert res["mean_diff"] < 0.0
    assert res["dm_stat"] < -2.0
    assert res["p_value"] < 0.05

    q_vals = benjamini_hochberg_fdr([0.001, 0.02, 0.40, 0.80])
    assert len(q_vals) == 4
    assert q_vals[0] <= q_vals[1] <= q_vals[2] <= q_vals[3]
    assert q_vals[0] < 0.01


def test_real_jogja_asof_join_if_scrapped_present() -> None:
    from pathlib import Path

    if not (Path("data/scrapped/01_pm25_observed/bmkg_sleman_new.csv").exists()):
        pytest.skip("data/scrapped not present")

    data = prepare_jogja_fusion_data("data/scrapped", horizon=1, lookback_window=12, weather_provider="open_meteo")
    assert data.is_operational is True
    assert data.audit_summary["zero_test_target_imputation_verified"] is True
    assert np.isfinite(data.test.y_target_raw).all()
    assert data.train.origin_timestamps_utc[-1] < data.val.origin_timestamps_utc[0]
    assert data.val.origin_timestamps_utc[-1] < data.test.origin_timestamps_utc[0]
