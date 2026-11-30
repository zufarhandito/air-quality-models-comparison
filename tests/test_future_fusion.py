"""Unit tests for thesis extension CIST_GNN_FutureFusion and future-forecast anti-leakage."""

import numpy as np
import pytest
import torch

from cist_gnn.data.stations import get_beijing_coordinates
from cist_gnn.graph.topology import build_station_graph
from cist_gnn.models.future_fusion import CIST_GNN_FutureFusion
from cist_gnn.utils.leakage import verify_future_fusion_no_leakage


def test_future_fusion_forward_backward_and_shapes() -> None:
    torch.manual_seed(7)
    edge_index, _, _ = build_station_graph(get_beijing_coordinates(), threshold_km=30.0)
    model = CIST_GNN_FutureFusion(
        num_features=9,
        future_weather_dim=4,
        calendar_dim=3,
        hidden_dim=64,
        gru_units=64,
        gat_heads=4,
        forecast_horizon=3,
    )

    B, N, L, F = 4, 12, 12, 9
    x_hist = torch.randn(B, N, L, F)
    w_future = torch.randn(B, N, 3, 4)
    c_calendar = torch.randn(B, N, 3)
    y = torch.randn(B, N, 1)

    preds, attn = model(x_hist, edge_index, w_future, c_calendar)
    assert preds.shape == (B, N, 1)
    assert attn.shape == (B, N, L, F)
    assert torch.isfinite(preds).all()
    assert torch.allclose(attn.sum(dim=-1), torch.ones(B, N, L), atol=1e-5)

    loss = torch.nn.functional.mse_loss(preds, y)
    loss.backward()

    # Check gradients flow to all active modules (skip unused base prediction_head)
    for name, param in model.named_parameters():
        if name.startswith("cist_gnn_base.prediction_head"):
            continue
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"


def test_future_fusion_shape_validation() -> None:
    edge_index, _, _ = build_station_graph(get_beijing_coordinates(), threshold_km=30.0)
    model = CIST_GNN_FutureFusion(future_weather_dim=4, calendar_dim=3, forecast_horizon=1)
    x_hist = torch.randn(2, 12, 12, 9)

    with pytest.raises(ValueError, match="w_future"):
        model(x_hist, edge_index, torch.randn(2, 12, 2, 4), torch.randn(2, 12, 3))

    with pytest.raises(ValueError, match="c_calendar"):
        model(x_hist, edge_index, torch.randn(2, 12, 1, 4), torch.randn(2, 12, 5))


def test_verify_future_fusion_no_leakage() -> None:
    origins = np.array(
        ["2024-01-01T06:00", "2024-01-01T07:00", "2024-01-01T08:00"],
        dtype="datetime64[h]",
    )
    targets = origins + np.timedelta64(1, "h")
    issued_ok = origins - np.timedelta64(1, "h")

    w_forecast = np.array([15.2, 16.0, 14.8])
    w_actual = np.array([15.5, 15.7, 15.1])

    checks = verify_future_fusion_no_leakage(
        origin_timestamps=origins,
        target_timestamps=targets,
        forecast_issued_at=issued_ok,
        w_future=w_forecast,
        w_future_actuals=w_actual,
    )
    assert all(checks.values())

    # Forecast issued AFTER origin -> leakage!
    issued_bad = origins + np.timedelta64(1, "h")
    with pytest.raises(AssertionError, match="forecast_issued_at"):
        verify_future_fusion_no_leakage(origins, targets, issued_bad)

    # Forecast identical to observed future actuals -> leakage!
    with pytest.raises(AssertionError, match="observed future actuals"):
        verify_future_fusion_no_leakage(
            origins, targets, issued_ok, w_future=w_actual, w_future_actuals=w_actual
        )
