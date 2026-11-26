"""Unit tests for CIST-GNN model modules, shapes, softmax attention, ablations, and gradients."""

import pytest
import torch
import torch.nn as nn

from cist_gnn.data.stations import get_beijing_coordinates
from cist_gnn.graph.topology import adjacency_to_edge_index, build_station_graph
from cist_gnn.models.cist_gnn import CIST_GNN, FeatureAttention


def test_feature_attention_softmax_paper_exact() -> None:
    """Eq. (7)-(8) & Fig. 7: Softmax attention weights are in [0, 1] and sum to 1.0 across F."""
    torch.manual_seed(0)
    module = FeatureAttention(num_features=9, activation="softmax")
    x = torch.randn(4, 12, 12, 9)
    x_weighted, weights = module(x)

    assert x_weighted.shape == x.shape
    assert weights.shape == x.shape
    assert torch.all((weights >= 0.0) & (weights <= 1.0))
    assert torch.allclose(weights.sum(dim=-1), torch.ones(4, 12, 12), atol=1e-6)
    assert torch.allclose(x_weighted, x * weights, atol=1e-6)


def test_feature_attention_sigmoid_optional() -> None:
    torch.manual_seed(0)
    module = FeatureAttention(num_features=9, activation="sigmoid")
    x = torch.randn(2, 12, 12, 9)
    x_weighted, weights = module(x)
    assert torch.all((weights >= 0.0) & (weights <= 1.0))
    assert torch.allclose(x_weighted, x * weights, atol=1e-6)


def test_cist_gnn_paper_defaults_and_shapes() -> None:
    """Verify exact Chauhan (2026) defaults: hidden=128, heads=4, linear head, softmax attention."""
    torch.manual_seed(1)
    edge_index, _, _ = build_station_graph(get_beijing_coordinates(), threshold_km=30.0)
    model = CIST_GNN()

    assert model.hidden_dim == 128
    assert model.gru_units == 128
    assert model.gat_heads == 4
    assert isinstance(model.prediction_head, nn.Linear)
    assert model.prediction_head.in_features == 128
    assert model.prediction_head.out_features == 1

    B, N, L, F = 8, 12, 12, 9
    x = torch.randn(B, N, L, F)

    h_last, attn_enc = model.encode(x, edge_index)
    assert h_last.shape == (B * N, 128)
    assert attn_enc.shape == (B, N, L, F)
    assert torch.allclose(attn_enc.sum(dim=-1), torch.ones(B, N, L), atol=1e-5)

    preds, attn_weights = model(x, edge_index)
    assert preds.shape == (B, N, 1)
    assert attn_weights.shape == (B, N, L, F)
    assert torch.isfinite(preds).all()


@pytest.mark.parametrize(
    "variant",
    ["full", "without_gat", "without_gru", "without_feature_attention"],
)
def test_cist_gnn_ablation_variants_forward_and_backward(variant: str) -> None:
    """All 4 Table 5 & Table 6 ablation variants must run forward and backward cleanly."""
    torch.manual_seed(42)
    edge_index, _, _ = build_station_graph(get_beijing_coordinates(), threshold_km=30.0)
    model = CIST_GNN(
        num_features=9,
        hidden_dim=32,
        gru_units=32,
        gat_heads=4,
        gat_dropout=0.2,
        variant=variant,
    )
    x = torch.randn(4, 12, 12, 9)
    y = torch.randn(4, 12, 1)

    preds, attn = model(x, edge_index)
    assert preds.shape == (4, 12, 1)
    assert attn.shape == (4, 12, 12, 9)

    loss = torch.nn.functional.mse_loss(preds, y)
    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"[{variant}] Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"[{variant}] Non-finite gradient for {name}"


def test_cist_gnn_batch_independence_and_snapshot_edges() -> None:
    """Verify batched forward matches per-sample forward and applies GAT edges to all snapshots."""
    torch.manual_seed(42)
    adj = torch.tensor(
        [
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    edge_index = adjacency_to_edge_index(adj)
    model = CIST_GNN(num_features=9, hidden_dim=16, gru_units=16, gat_heads=4, gat_dropout=0.0)
    model.eval()

    B, N, L, F = 3, 3, 5, 9
    x = torch.randn(B, N, L, F)

    with torch.no_grad():
        preds_batched, attn_batched = model(x, edge_index)
        for b in range(B):
            pred_single, attn_single = model(x[b : b + 1], edge_index)
            assert torch.allclose(preds_batched[b : b + 1], pred_single, atol=1e-5)
            assert torch.allclose(attn_batched[b : b + 1], attn_single, atol=1e-5)

        x_perturbed = x.clone()
        x_perturbed[2, 1, L - 1, :] += 5.0
        preds_perturbed, _ = model(x_perturbed, edge_index)

        # Connected neighbor node 0 in batch 2 changes
        assert not torch.allclose(preds_perturbed[2, 0], preds_batched[2, 0], atol=1e-5)
        # Isolated node 2 in batch 2 stays identical
        assert torch.allclose(preds_perturbed[2, 2], preds_batched[2, 2], atol=1e-6)
        # Other batch elements stay identical
        assert torch.allclose(preds_perturbed[:2], preds_batched[:2], atol=1e-6)
