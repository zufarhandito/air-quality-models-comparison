"""Thesis Extension: CIST-GNN with Future Meteorological Forecast & Calendar Fusion (Spec Sec 7)."""

from __future__ import annotations

import torch
import torch.nn as nn

from cist_gnn.config import FeatureAttentionActivation, ModelVariant
from cist_gnn.models.cist_gnn import CIST_GNN


class CIST_GNN_FutureFusion(nn.Module):
    """Extended CIST-GNN fusing operational future weather forecasts and target calendar context.

    Pipeline (Spec Section 7):
      - Historical observations [B, N, L, F] -> CIST_GNN.encode() -> h_hist [B*N, gru_units]
      - Future weather forecasts [B, N, Horizon, F_w] -> Future Weather Encoder -> z_fut [B*N, 32]
      - Target calendar context [B, N, F_cal] -> Calendar Encoder -> c_emb [B*N, 16]
      - Concat [h_hist, z_fut, c_emb] -> Extended Prediction Head MLP -> [B, N, 1]

    Note:
      Operational leakage guard (Spec Section 8): `w_future` MUST only contain forecasts issued
      at or before prediction origin time `t` (`forecast_issued_at <= t`), never observed future
      actuals from `t + h`.
    """

    def __init__(
        self,
        num_features: int = 9,
        future_weather_dim: int = 4,
        calendar_dim: int = 3,
        hidden_dim: int = 128,
        gru_units: int = 128,
        gat_heads: int = 4,
        gat_dropout: float = 0.2,
        gat_add_self_loops: bool = False,
        feature_attention_activation: FeatureAttentionActivation = "softmax",
        variant: ModelVariant = "full",
        forecast_horizon: int = 1,
        future_embed_dim: int = 32,
        calendar_embed_dim: int = 16,
    ) -> None:
        super().__init__()
        if future_weather_dim < 1:
            raise ValueError("future_weather_dim must be >= 1")
        if calendar_dim < 1:
            raise ValueError("calendar_dim must be >= 1")
        if forecast_horizon < 1:
            raise ValueError("forecast_horizon must be >= 1")

        self.num_features = num_features
        self.future_weather_dim = future_weather_dim
        self.calendar_dim = calendar_dim
        self.forecast_horizon = forecast_horizon

        # Base CIST-GNN spatio-temporal encoder backbone
        self.cist_gnn_base = CIST_GNN(
            num_features=num_features,
            hidden_dim=hidden_dim,
            gru_units=gru_units,
            gat_heads=gat_heads,
            gat_dropout=gat_dropout,
            gat_add_self_loops=gat_add_self_loops,
            feature_attention_activation=feature_attention_activation,
            variant=variant,
        )

        # Future Meteorological Forecast Encoder
        self.future_encoder = nn.Sequential(
            nn.Linear(future_weather_dim * forecast_horizon, future_embed_dim),
            nn.ReLU(),
            nn.Linear(future_embed_dim, future_embed_dim),
        )

        # Target Calendar Context Encoder
        self.calendar_encoder = nn.Sequential(
            nn.Linear(calendar_dim, calendar_embed_dim),
            nn.ReLU(),
        )

        # Extended Fusion Prediction Head
        fusion_input_dim = gru_units + future_embed_dim + calendar_embed_dim
        self.extended_prediction_head = nn.Sequential(
            nn.Linear(fusion_input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(
        self,
        x_hist: torch.Tensor,
        edge_index: torch.Tensor,
        w_future: torch.Tensor,
        c_calendar: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass for CIST-GNN Future Fusion.

        Args:
            x_hist: Historical observations tensor of shape [B, N, L, F].
            edge_index: Static graph edge indices of shape [2, E] with node ids in [0, N-1].
            w_future: Operational future weather forecasts of shape [B, N, Horizon, F_w].
            c_calendar: Cyclical/context calendar features for target time of shape [B, N, F_cal].

        Returns:
            predictions: Predicted PM2.5 tensor of shape [B, N, 1].
            attn_weights: Historical feature importance weights of shape [B, N, L, F].
        """
        if x_hist.ndim != 4:
            raise ValueError(f"Expected x_hist shape [B, N, L, F], got {tuple(x_hist.shape)}")
        B, N, _, _ = x_hist.shape

        expected_w = (B, N, self.forecast_horizon, self.future_weather_dim)
        if tuple(w_future.shape) != expected_w:
            raise ValueError(f"Expected w_future shape {expected_w}, got {tuple(w_future.shape)}")

        expected_c = (B, N, self.calendar_dim)
        if tuple(c_calendar.shape) != expected_c:
            raise ValueError(f"Expected c_calendar shape {expected_c}, got {tuple(c_calendar.shape)}")

        # 1. Historical Spatio-Temporal Representation via CIST-GNN backbone
        h_hist, attn_weights = self.cist_gnn_base.encode(x_hist, edge_index)  # [B * N, gru_units]

        # 2. Encode Future Weather Forecasts
        w_fut_flat = w_future.reshape(B * N, self.forecast_horizon * self.future_weather_dim)
        z_fut = self.future_encoder(w_fut_flat)  # [B * N, future_embed_dim]

        # 3. Encode Calendar Context
        c_cal_flat = c_calendar.reshape(B * N, self.calendar_dim)
        c_emb = self.calendar_encoder(c_cal_flat)  # [B * N, calendar_embed_dim]

        # 4. Fuse representations & regress target PM2.5
        fusion_vector = torch.cat([h_hist, z_fut, c_emb], dim=-1)
        raw_pred = self.extended_prediction_head(fusion_vector)  # [B * N, 1]
        predictions = raw_pred.view(B, N, 1)

        return predictions, attn_weights
