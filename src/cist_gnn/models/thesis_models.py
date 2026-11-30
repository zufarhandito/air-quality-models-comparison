"""BAB 3 Models for H1 (Future Weather Fusion) & H2 (Spatial Graph Learning on N=3).

Implements all controlled architectures from BAB 2 & BAB 3 (Tables 3.5 & 3.6):
  - DistanceModulatedGATLayer (Eq. 3.3): supports both Binary K3 and Gaussian Kernel prior A_ij
  - NodewiseFusionHead:
      * "none"   : Historical + Calendar only (A2, A4, A6)
      * "concat" : Concatenation Fusion (Eq. 2.10: A3, A5, A7, B5_Concat)
      * "gated"  : Calendar-Conditioned Gated Fusion (Eq. 2.11: A8, B5_Gated)
                   g = sigmoid(W_g [H_tilde || Z_tilde || C] + b_g) in (0, 1)^d
                   F = (1 - g) * H_tilde + g * Z_tilde
                   (higher g => greater adaptive weight on Future Weather Forecasts!)
  - JogjaCISTGNN (B3 No-GAT, B4 Binary K3, B5 Gaussian GAT; with none/concat/gated fusion)
  - LocalGRUBaseline (A2 / A3 / B1): strictly per-station temporal baseline (no neighbor access)
  - MultiStationGRUBaseline (A4 / A5 / B2): joint 3-station temporal baseline (no graph structure)
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from cist_gnn.models.cist_gnn import FeatureAttention

GraphMode = Literal["none", "binary_k3", "gaussian_gat"]
FusionMode = Literal["none", "concat", "gated"]


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class DistanceModulatedGATLayer(nn.Module):
    """Multi-head Dense GAT with continuous distance-modulated prior A_ij (BAB 3 Eq. 3.3).

    For each attention head h in [0 .. heads-1]:
        e_ij = LeakyReLU(a_src^T (W h_i) + a_dst^T (W h_j))
        alpha_ij = (A_ij * exp(e_ij)) / sum_{k in N(i)} (A_ik * exp(e_ik))
                 = softmax_j(e_ij + log(A_ij))  over valid neighbors (A_ij > 0)
        h'_i = (1/H) * sum_h sum_j alpha_{ij}^{(h)} (W^{(h)} h_j)
    Returns both node embeddings [B, L, N, hidden_dim] and head-averaged attention [B, L, N, N].
    """

    def __init__(
        self,
        in_features: int,
        hidden_dim: int,
        heads: int = 4,
        dropout: float = 0.2,
        negative_slope: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.negative_slope = negative_slope

        self.W = nn.Linear(in_features, heads * hidden_dim, bias=False)
        self.att_src = nn.Parameter(torch.empty(heads, hidden_dim))
        self.att_dst = nn.Parameter(torch.empty(heads, hidden_dim))
        self.bias = nn.Parameter(torch.zeros(hidden_dim))
        self.attn_dropout = nn.Dropout(p=dropout)
        self.out_dropout = nn.Dropout(p=dropout)

        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)

    def forward(
        self,
        x: torch.Tensor,
        adj_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply distance-modulated multi-head GAT across [B, L, N, F].

        Args:
            x: Tensor of shape [B, L, N, in_features].
            adj_weights: Non-negative spatial weight matrix [N, N] (binary K3 or Gaussian kernel).

        Returns:
            out: Tensor of shape [B, L, N, hidden_dim].
            mean_alpha: Head-averaged spatial attention matrix [B, L, N, N].
        """
        B, L, N, _ = x.shape
        h = self.W(x).view(B, L, N, self.heads, self.hidden_dim)  # [B, L, N, H, D]
        h = h.permute(0, 1, 3, 2, 4)  # [B, L, H, N, D]

        # Additive decomposition of a^T [W h_i || W h_j] = a_src^T (W h_i) + a_dst^T (W h_j)
        score_i = (h * self.att_src.view(1, 1, self.heads, 1, self.hidden_dim)).sum(dim=-1)  # [B, L, H, N]
        score_j = (h * self.att_dst.view(1, 1, self.heads, 1, self.hidden_dim)).sum(dim=-1)  # [B, L, H, N]
        e = F.leaky_relu(score_i.unsqueeze(-1) + score_j.unsqueeze(-2), negative_slope=self.negative_slope)

        # Inject continuous distance prior A_ij in log-space (Eq. 3.3):
        # alpha_ij = A_ij * exp(e_ij) / sum_k A_ik * exp(e_ik)
        prior = adj_weights.to(device=x.device, dtype=x.dtype)
        mask = prior <= 0.0
        log_prior = torch.log(prior.clamp(min=1e-8))
        logits = e + log_prior.view(1, 1, 1, N, N)
        logits = logits.masked_fill(mask.view(1, 1, 1, N, N), float("-inf"))

        alpha = torch.softmax(logits, dim=-1)  # [B, L, H, N, N]
        mean_alpha = alpha.mean(dim=2)         # [B, L, N, N] (for S4 interpretability)

        alpha_drop = self.attn_dropout(alpha)
        out = torch.matmul(alpha_drop, h)      # [B, L, H, N, D]
        out = out.mean(dim=2) + self.bias      # Average heads -> [B, L, N, D]
        out = self.out_dropout(F.relu(out))
        return out, mean_alpha


class FutureWeatherEncoder(nn.Module):
    """Two-layer MLP encoder for operational future weather covariates (BAB 3 Sec 3.4.2)."""

    def __init__(
        self,
        in_features: int,
        embed_dim: int = 32,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, embed_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
        )

    def forward(self, w_future: torch.Tensor) -> torch.Tensor:
        return self.net(w_future)


class NodewiseFusionHead(nn.Module):
    """Node-wise fusion & regression head supporting none / concat (Eq. 2.10) / gated (Eq. 2.11)."""

    def __init__(
        self,
        hist_dim: int,
        future_in_dim: int,
        calendar_dim: int,
        fusion_mode: FusionMode = "gated",
        future_embed_dim: int = 32,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if fusion_mode not in ("none", "concat", "gated"):
            raise ValueError(f"Unknown fusion_mode: {fusion_mode!r}")
        self.fusion_mode = fusion_mode
        self.hist_dim = hist_dim

        self.future_encoder: FutureWeatherEncoder | None = (
            None
            if fusion_mode == "none"
            else FutureWeatherEncoder(future_in_dim, embed_dim=future_embed_dim, dropout=dropout)
        )

        if fusion_mode == "none":
            head_in = hist_dim + calendar_dim
        elif fusion_mode == "concat":
            head_in = hist_dim + future_embed_dim + calendar_dim
        else:
            # Gated fusion (Eq. 2.11): project H_t and Z_{t+h|t} to common latent dim d = hist_dim
            self.hist_proj = nn.Linear(hist_dim, hist_dim)
            self.fut_proj = nn.Linear(future_embed_dim, hist_dim)
            self.gate_layer = nn.Linear(hist_dim * 2 + calendar_dim, hist_dim)
            head_in = hist_dim

        mid_dim = max(16, hist_dim // 2)
        self.mlp_head = nn.Sequential(
            nn.Linear(head_in, mid_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(mid_dim, 1),
        )

    def forward(
        self,
        h_hist: torch.Tensor,
        w_future: torch.Tensor,
        c_calendar: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Fuse historical [B, N, D], future weather [B, N, F_w], and calendar [B, N, F_cal].

        Returns:
            preds: [B, N, 1]
            gate:  [B, N, D] adaptive weight on future weather (only when fusion_mode == "gated")
        """
        gate: torch.Tensor | None = None
        if self.fusion_mode == "none":
            fused = torch.cat([h_hist, c_calendar], dim=-1)
        elif self.fusion_mode == "concat":
            assert self.future_encoder is not None
            z_fut = self.future_encoder(w_future)
            fused = torch.cat([h_hist, z_fut, c_calendar], dim=-1)
        else:
            assert self.future_encoder is not None
            z_fut = self.future_encoder(w_future)
            h_tilde = self.hist_proj(h_hist)
            z_tilde = self.fut_proj(z_fut)
            # Gate g in (0, 1)^d conditioned on calendar context C_{t+h}:
            # g -> 1 means greater reliance on Future Weather; g -> 0 means historical persistence
            gate = torch.sigmoid(self.gate_layer(torch.cat([h_tilde, z_tilde, c_calendar], dim=-1)))
            fused = (1.0 - gate) * h_tilde + gate * z_tilde

        preds = self.mlp_head(fused)  # [B, N, 1]
        return preds, gate


class JogjaCISTGNN(nn.Module):
    """Modular BAB 3 CIST-GNN covering A6, A7, A8, B3 (no GAT), B4 (Binary K3), B5 (Gaussian GAT)."""

    def __init__(
        self,
        num_hist_features: int,
        num_future_features: int,
        num_calendar_features: int,
        hidden_dim: int = 32,
        gat_heads: int = 4,
        dropout: float = 0.2,
        graph_mode: GraphMode = "gaussian_gat",
        fusion_mode: FusionMode = "gated",
    ) -> None:
        super().__init__()
        self.graph_mode = graph_mode
        self.fusion_mode = fusion_mode
        self.hidden_dim = hidden_dim

        self.feature_attention = FeatureAttention(num_features=num_hist_features, activation="softmax")

        self.gat: DistanceModulatedGATLayer | None = None
        self.node_proj: nn.Sequential | None = None
        if graph_mode == "none":
            self.node_proj = nn.Sequential(
                nn.Linear(num_hist_features, hidden_dim),
                nn.ReLU(),
                nn.Dropout(p=dropout),
            )
        else:
            self.gat = DistanceModulatedGATLayer(
                in_features=num_hist_features,
                hidden_dim=hidden_dim,
                heads=gat_heads,
                dropout=dropout,
            )

        self.temporal_gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )

        self.fusion_head = NodewiseFusionHead(
            hist_dim=hidden_dim,
            future_in_dim=num_future_features,
            calendar_dim=num_calendar_features,
            fusion_mode=fusion_mode,
            future_embed_dim=max(16, hidden_dim // 2),
            dropout=dropout,
        )

    def forward(
        self,
        x_hist: torch.Tensor,
        w_future: torch.Tensor,
        c_calendar: torch.Tensor,
        adj_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | None]]:
        B, N, L, F_in = x_hist.shape

        # Stage 1: Softmax Feature Attention -> [B, N, L, F]
        x_attn, feat_weights = self.feature_attention(x_hist)

        # Stage 2: Spatial Layer (None / Binary K3 / Gaussian GAT)
        x_blnf = x_attn.permute(0, 2, 1, 3).contiguous()  # [B, L, N, F]
        spatial_alpha: torch.Tensor | None = None
        if self.gat is not None:
            if adj_weights is None:
                adj_weights = torch.ones((N, N), device=x_hist.device, dtype=x_hist.dtype)
            spatial_out, spatial_alpha = self.gat(x_blnf, adj_weights)  # [B, L, N, D]
        else:
            assert self.node_proj is not None
            spatial_out = self.node_proj(x_blnf)

        # Stage 3: Temporal GRU per station
        seq = spatial_out.permute(0, 2, 1, 3).contiguous().view(B * N, L, self.hidden_dim)
        gru_out, _ = self.temporal_gru(seq)
        h_last = gru_out[:, -1, :].view(B, N, self.hidden_dim)

        # Stage 4: Node-wise Future Weather + Calendar Fusion -> [B, N, 1]
        preds, gate = self.fusion_head(h_last, w_future, c_calendar)

        diagnostics: dict[str, torch.Tensor | None] = {
            "feature_attn": feat_weights,
            "spatial_attn": spatial_alpha,
            "fusion_gate": gate,
        }
        return preds, diagnostics


class LocalGRUBaseline(nn.Module):
    """A2 / A3 / B1: Per-station independent GRU (zero neighbor access, fair capacity)."""

    def __init__(
        self,
        num_hist_features: int,
        num_future_features: int,
        num_calendar_features: int,
        hidden_dim: int = 32,
        dropout: float = 0.2,
        fusion_mode: FusionMode = "none",
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.fusion_mode = fusion_mode
        self.input_proj = nn.Sequential(
            nn.Linear(num_hist_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout),
        )
        self.gru = nn.GRU(input_size=hidden_dim, hidden_size=hidden_dim, batch_first=True)
        self.fusion_head = NodewiseFusionHead(
            hist_dim=hidden_dim,
            future_in_dim=num_future_features,
            calendar_dim=num_calendar_features,
            fusion_mode=fusion_mode,
            future_embed_dim=max(16, hidden_dim // 2),
            dropout=dropout,
        )

    def forward(
        self,
        x_hist: torch.Tensor,
        w_future: torch.Tensor,
        c_calendar: torch.Tensor,
        adj_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | None]]:
        B, N, L, F_in = x_hist.shape
        # Each station processed completely independently -> zero neighbor access
        x_seq = self.input_proj(x_hist.reshape(B * N, L, F_in))
        gru_out, _ = self.gru(x_seq)
        h_last = gru_out[:, -1, :].view(B, N, self.hidden_dim)
        preds, gate = self.fusion_head(h_last, w_future, c_calendar)
        return preds, {"feature_attn": None, "spatial_attn": None, "fusion_gate": gate}


class MultiStationGRUBaseline(nn.Module):
    """A4 / A5 / B2: Joint multi-station GRU (concatenates all N stations, NO graph structure)."""

    def __init__(
        self,
        num_stations: int,
        num_hist_features: int,
        num_future_features: int,
        num_calendar_features: int,
        hidden_dim: int = 32,
        dropout: float = 0.2,
        fusion_mode: FusionMode = "none",
    ) -> None:
        super().__init__()
        self.num_stations = num_stations
        self.hidden_dim = hidden_dim
        self.fusion_mode = fusion_mode

        joint_hidden = hidden_dim * num_stations
        self.input_proj = nn.Sequential(
            nn.Linear(num_stations * num_hist_features, joint_hidden),
            nn.ReLU(),
            nn.Dropout(p=dropout),
        )
        self.gru = nn.GRU(input_size=joint_hidden, hidden_size=joint_hidden, batch_first=True)
        self.fusion_head = NodewiseFusionHead(
            hist_dim=hidden_dim,
            future_in_dim=num_future_features,
            calendar_dim=num_calendar_features,
            fusion_mode=fusion_mode,
            future_embed_dim=max(16, hidden_dim // 2),
            dropout=dropout,
        )

    def forward(
        self,
        x_hist: torch.Tensor,
        w_future: torch.Tensor,
        c_calendar: torch.Tensor,
        adj_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | None]]:
        B, N, L, F_in = x_hist.shape
        # Concatenate all N stations per timestep: [B, L, N * F] -> implicit cross-station mixing
        x_joint = x_hist.permute(0, 2, 1, 3).contiguous().view(B, L, N * F_in)
        gru_out, _ = self.gru(self.input_proj(x_joint))
        h_last = gru_out[:, -1, :].view(B, N, self.hidden_dim)
        preds, gate = self.fusion_head(h_last, w_future, c_calendar)
        return preds, {"feature_attn": None, "spatial_attn": None, "fusion_gate": gate}


# Canonical BAB 3 Model Registry (Tables 3.5 & 3.6)
BAB3_MODEL_SPECS: dict[str, dict[str, str]] = {
    "A2_GRU_Local_Hist": {"family": "gru_local", "graph": "none", "fusion": "none", "label": "A2/B1: GRU Lokal (Hist)"},
    "A3_GRU_Local_Future": {"family": "gru_local", "graph": "none", "fusion": "concat", "label": "A3/B1+: GRU Lokal + Weather"},
    "A4_GRU_Multi_Hist": {"family": "gru_multi", "graph": "none", "fusion": "none", "label": "A4/B2: GRU Multistasiun (Hist)"},
    "A5_GRU_Multi_Future": {"family": "gru_multi", "graph": "none", "fusion": "gated", "label": "A5/B2+: GRU Multistasiun + Weather"},
    "B3_NoGAT_Hist": {"family": "cist", "graph": "none", "fusion": "none", "label": "B3: CIST-GNN tanpa GAT (Hist)"},
    "B3_NoGAT_Future": {"family": "cist", "graph": "none", "fusion": "gated", "label": "B3+: CIST-GNN tanpa GAT + Weather"},
    "A6_CIST_K3_Hist": {"family": "cist", "graph": "binary_k3", "fusion": "none", "label": "A6/B4: CIST-GNN K3 (Hist)"},
    "A7_CIST_K3_Concat": {"family": "cist", "graph": "binary_k3", "fusion": "concat", "label": "A7/B4+: CIST-GNN K3 + Concat"},
    "A8_CIST_K3_Gated": {"family": "cist", "graph": "binary_k3", "fusion": "gated", "label": "A8/B4+: CIST-GNN K3 + Gated"},
    "B5_CIST_Gauss_Hist": {"family": "cist", "graph": "gaussian_gat", "fusion": "none", "label": "B5: CIST-GNN Gaussian GAT (Hist)"},
    "B5_CIST_Gauss_Concat": {"family": "cist", "graph": "gaussian_gat", "fusion": "concat", "label": "B5+: CIST-GNN Gaussian + Concat"},
    "B5_CIST_Gauss_Gated": {"family": "cist", "graph": "gaussian_gat", "fusion": "gated", "label": "B5+: CIST-GNN Gaussian + Gated"},
}


def build_bab3_model(
    model_key: str,
    num_stations: int,
    num_hist_features: int,
    num_future_features: int,
    num_calendar_features: int,
    hidden_dim: int = 32,
    gat_heads: int = 4,
    dropout: float = 0.2,
) -> nn.Module:
    if model_key not in BAB3_MODEL_SPECS:
        raise ValueError(f"Unknown BAB 3 model_key: {model_key!r}")
    spec = BAB3_MODEL_SPECS[model_key]
    family = spec["family"]
    fusion: FusionMode = spec["fusion"]  # type: ignore[assignment]
    if family == "gru_local":
        return LocalGRUBaseline(
            num_hist_features=num_hist_features,
            num_future_features=num_future_features,
            num_calendar_features=num_calendar_features,
            hidden_dim=hidden_dim,
            dropout=dropout,
            fusion_mode=fusion,
        )
    if family == "gru_multi":
        return MultiStationGRUBaseline(
            num_stations=num_stations,
            num_hist_features=num_hist_features,
            num_future_features=num_future_features,
            num_calendar_features=num_calendar_features,
            hidden_dim=hidden_dim,
            dropout=dropout,
            fusion_mode=fusion,
        )
    graph: GraphMode = spec["graph"]  # type: ignore[assignment]
    return JogjaCISTGNN(
        num_hist_features=num_hist_features,
        num_future_features=num_future_features,
        num_calendar_features=num_calendar_features,
        hidden_dim=hidden_dim,
        gat_heads=gat_heads,
        dropout=dropout,
        graph_mode=graph,
        fusion_mode=fusion,
    )
