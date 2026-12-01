"""Baseline CIST-GNN model architecture (Chauhan et al., 2026; Scientific Reports)."""

from __future__ import annotations

import torch
import torch.nn as nn

try:
    from torch_geometric.nn import GATConv
except ImportError:  # pragma: no cover - allows pure-PyTorch BAB 3 models on lightweight VPS
    GATConv = None  # type: ignore[assignment,misc]

from cist_gnn.config import FeatureAttentionActivation, ModelVariant, PredictionHeadType
from cist_gnn.graph.topology import batch_edge_index


class FeatureAttention(nn.Module):
    """Module 1: Interpretable Feature Attention Layer (Sec 4.5, Eq. 7 & 8; Fig. 7).

    Computes adaptive importance weights alpha for each of the F input features:
        Paper exact (activation="softmax"):
            alpha_i = exp(W x_i + b) / sum_j exp(W x_j + b),  sum_i alpha_i = 1
        Alternative (activation="sigmoid"):
            alpha_i = sigmoid(W x_i + b) in [0, 1]
    Then outputs X' = alpha * X (Hadamard product).
    """

    def __init__(
        self,
        num_features: int = 9,
        activation: FeatureAttentionActivation = "softmax",
    ) -> None:
        super().__init__()
        if activation not in ("softmax", "sigmoid"):
            raise ValueError(f"activation must be 'softmax' or 'sigmoid', got {activation!r}")
        self.activation = activation
        self.score_layer = nn.Linear(num_features, num_features)
        self.act: nn.Module = nn.Softmax(dim=-1) if activation == "softmax" else nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply feature attention.

        Args:
            x: Input tensor of shape [B, N, L, F].

        Returns:
            x_weighted: Weighted feature tensor of shape [B, N, L, F].
            weights: Feature attribution weights of shape [B, N, L, F].
        """
        weights = self.act(self.score_layer(x))
        x_weighted = x * weights
        return x_weighted, weights


class SpatialGATModule(nn.Module):
    """Module 2: Multi-head Graph Attention Network (Sec 4.6, Eq. 9-11; Table 3)."""

    def __init__(
        self,
        in_features: int = 9,
        hidden_dim: int = 128,
        heads: int = 4,
        dropout: float = 0.2,
        add_self_loops: bool = False,
    ) -> None:
        super().__init__()
        if GATConv is None:
            raise ImportError(
                "torch-geometric is required for SpatialGATModule (CIST_GNN baseline). "
                "Install torch-geometric or use pure-PyTorch BAB 3 models in thesis_models.py."
            )
        self.gat = GATConv(
            in_channels=in_features,
            out_channels=hidden_dim,
            heads=heads,
            concat=False,
            dropout=dropout,
            add_self_loops=add_self_loops,
        )
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Apply multi-head GAT spatial aggregation.

        Args:
            x: Flattened node features of shape [B * L * N, F].
            edge_index: Batched or single graph COO edge indices [2, E_total].

        Returns:
            Activated spatial features of shape [B * L * N, hidden_dim].
        """
        out = self.gat(x, edge_index)
        return self.dropout(self.relu(out))


class CIST_GNN(nn.Module):
    """Complete CIST-GNN Architecture (Chauhan et al., 2026) with Table 5/6 Ablation support.

    Paper-exact default pipeline (variant="full"):
      1. FeatureAttention (Softmax, Eq. 7-8): [B, N, L, F] -> [B, N, L, F]
      2. SpatialGATModule (4 heads, hidden=128, dropout=0.2, Eq. 9-11): -> [B * N, L, 128]
      3. Temporal GRU (hidden=128, Eq. 12-15): -> h_T [B * N, 128]
      4. Prediction Layer (Linear 128 -> 1, Eq. 16 & Fig. 2): -> [B, N, 1]

    Ablation variants (Table 5 & Table 6):
      - "full": Full CIST-GNN
      - "without_feature_attention": Bypasses FeatureAttention
      - "without_gat": Replaces GAT with node-wise Linear projection (no neighbor message passing)
      - "without_gru": Bypasses GRU and uses final timestep spatial embedding directly
    """

    def __init__(
        self,
        num_features: int = 9,
        hidden_dim: int = 128,
        gru_units: int = 128,
        gat_heads: int = 4,
        gat_dropout: float = 0.2,
        gat_add_self_loops: bool = False,
        feature_attention_activation: FeatureAttentionActivation = "softmax",
        prediction_head_type: PredictionHeadType = "linear",
        variant: ModelVariant = "full",
    ) -> None:
        super().__init__()
        if variant not in ("full", "without_gat", "without_gru", "without_feature_attention"):
            raise ValueError(f"Unknown variant: {variant!r}")
        if prediction_head_type not in ("linear", "mlp"):
            raise ValueError(f"Unknown prediction_head_type: {prediction_head_type!r}")

        self.num_features = num_features
        self.hidden_dim = hidden_dim
        self.gru_units = gru_units
        self.gat_heads = gat_heads
        self.variant = variant
        self.prediction_head_type = prediction_head_type

        # Stage 1: Interpretable Feature Attention
        self.feature_attention: FeatureAttention | None = (
            None
            if variant == "without_feature_attention"
            else FeatureAttention(
                num_features=num_features,
                activation=feature_attention_activation,
            )
        )

        # Stage 2: Spatial GAT Layer (or node-wise Linear fallback for "without_gat" ablation)
        self.spatial_gat: SpatialGATModule | None = None
        self.node_projection: nn.Sequential | None = None
        if variant == "without_gat":
            self.node_projection = nn.Sequential(
                nn.Linear(num_features, hidden_dim),
                nn.ReLU(),
                nn.Dropout(p=gat_dropout),
            )
        else:
            self.spatial_gat = SpatialGATModule(
                in_features=num_features,
                hidden_dim=hidden_dim,
                heads=gat_heads,
                dropout=gat_dropout,
                add_self_loops=gat_add_self_loops,
            )

        # Stage 3: Temporal GRU Layer (bypassed in "without_gru" ablation)
        self.temporal_gru: nn.GRU | None = None
        self.no_gru_projection: nn.Linear | None = None
        if variant == "without_gru":
            if hidden_dim != gru_units:
                self.no_gru_projection = nn.Linear(hidden_dim, gru_units)
        else:
            self.temporal_gru = nn.GRU(
                input_size=hidden_dim,
                hidden_size=gru_units,
                batch_first=True,
            )

        # Stage 4: Prediction Layer (Paper Eq. 16: single Linear(gru_units, 1))
        if prediction_head_type == "linear":
            self.prediction_head: nn.Module = nn.Linear(gru_units, 1)
        else:
            self.prediction_head = nn.Sequential(
                nn.Linear(gru_units, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
            )

    def encode(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract spatio-temporal node representations prior to the prediction head.

        Args:
            x: Input tensor of shape [B, N, L, F].
            edge_index: Static graph COO edge indices of shape [2, E] with node ids in [0, N-1].

        Returns:
            h_last: Final node representations of shape [B * N, gru_units].
            attn_weights: Feature attention weights of shape [B, N, L, F].
        """
        if x.ndim != 4:
            raise ValueError(f"Expected 4D input [B, N, L, F], got shape {tuple(x.shape)}")
        B, N, L, F = x.shape
        if F != self.num_features:
            raise ValueError(f"Expected {self.num_features} features, got {F}")

        # Stage 1: Feature Attention -> [B, N, L, F]
        if self.feature_attention is not None:
            x_attn, attn_weights = self.feature_attention(x)
        else:
            x_attn = x
            attn_weights = torch.full_like(x, 1.0 / float(F))

        # Stage 2: Spatial Extraction per independent (batch, timestep) snapshot
        # Permute [B, N, L, F] -> [B, L, N, F] so each contiguous N-row block is one snapshot
        x_spatial_in = x_attn.permute(0, 2, 1, 3).contiguous().view(B * L * N, F)
        if self.spatial_gat is not None:
            batched_edges = batch_edge_index(edge_index, num_nodes=N, num_graphs=B * L)
            spatial_features = self.spatial_gat(x_spatial_in, batched_edges)
        else:
            assert self.node_projection is not None
            spatial_features = self.node_projection(x_spatial_in)

        # Reshape back to per-node temporal sequences: [B * N, L, hidden_dim]
        spatial_features_seq = (
            spatial_features.view(B, L, N, self.hidden_dim)
            .permute(0, 2, 1, 3)
            .contiguous()
            .view(B * N, L, self.hidden_dim)
        )

        # Stage 3: Temporal GRU (or last-step passthrough for "without_gru" ablation)
        if self.temporal_gru is not None:
            gru_out, _ = self.temporal_gru(spatial_features_seq)
            h_last = gru_out[:, -1, :]  # [B * N, gru_units]
        else:
            h_last = spatial_features_seq[:, -1, :]
            if self.no_gru_projection is not None:
                h_last = self.no_gru_projection(h_last)

        return h_last, attn_weights

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass for CIST-GNN.

        Args:
            x: Historical observations tensor of shape [B, N, L, F].
            edge_index: Graph edge indices of shape [2, E] with node indices in [0, N-1].

        Returns:
            predictions: Predicted PM2.5 tensor of shape [B, N, 1].
            attn_weights: Feature importance weights of shape [B, N, L, F].
        """
        B, N, _, _ = x.shape
        h_last, attn_weights = self.encode(x, edge_index)
        raw_pred = self.prediction_head(h_last)  # [B * N, 1]
        predictions = raw_pred.view(B, N, 1)
        return predictions, attn_weights
