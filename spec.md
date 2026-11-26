# REPLICATION SPECIFICATION & ARCHITECTURAL BLUEPRINT: CIST-GNN

**Target Paper:** *Interpretable Spatio-Temporal Graph Neural Networks for Air Quality Prediction under Real-World Multi-Station Monitoring Data* (Chauhan et al., 2026, *Scientific Reports*).  
**Implementation Target:** PyTorch & PyTorch Geometric (`torch_geometric`).  
**Document Purpose:** Complete blueprint specification for automated AI Agents and Machine Learning engineers to plan, construct, and train the exact CIST-GNN baseline and its thesis extensions without ambiguity.

-----

## 1\. Executive Overview & Data Pipeline Architecture

The CIST-GNN architecture models spatio-temporal air quality observations across a multi-station sensor network. It processes sequential pollutant and meteorological inputs using a 4-stage sequential pipeline:

``` 
[Input Tensor X] 
       │
       ▼
[Stage 1: Interpretable Feature Attention Module]
       │
       ▼
[Stage 2: Spatial Graph Attention Network (GAT)]
       │
       ▼
[Stage 3: Temporal Gated Recurrent Unit (GRU)]
       │
       ▼
[Stage 4: Prediction Head (MLP Regressor)]
       │
       ▼
[Predicted PM2.5 Tensor Y_pred]

```

### Primary Tensor Dimensions Guide

  * **B**: Batch Size (e.g., 32 or 64)
  * **N**: Number of Nodes / Monitoring Stations (N = 12 for UCI Beijing; N = 3 for Yogyakarta case study)
  * **L**: Lookback Sequence Length / Historical Windows (L = 12 time steps, corresponding to 12 hours)
  * **F**: Number of Input Features per node per time step (F = 9)
  * **H\_spatial**: Spatial Hidden Representation Dimension (e.g., 64)
  * **H\_temporal**: GRU Hidden State Dimension (e.g., 64)

-----

## 2\. Dataset & Preprocessing Specification

### 2.1 Source Data Attributes

  * **Benchmark Dataset:** UCI Beijing Multi-Site Air Quality Dataset (2013–2017).
  * **Station Count (N):** 12 monitoring stations (Aotizhongxin, Changping, Dingling, Dongsi, Guanyuan, Gucheng, Huairou, Nongzhanguan, Shunyi, Tiantan, Wanliu, Wanshouxigong).
  * **Temporal Resolution:** Hourly continuous observations (420,768 records per station).

### 2.2 Feature Vector Channels (F = 9)

Each node vector x\_(i,t) at station i and time step t contains exactly 9 numerical features in the following index order:

1.  `PM2.5` (µg/m³) - Continuous target pollutant
2.  `PM10` (µg/m³) - Particulate matter \<= 10µm
3.  `SO2` (µg/m³) - Sulfur dioxide
4.  `NO2` (µg/m³) - Nitrogen dioxide
5.  `CO` (µg/m³) - Carbon monoxide
6.  `O3` (µg/m³) - Ozone
7.  `TEMP` (°C) - Temperature
8.  `PRES` / `DEWP` / `RH` - Atmospheric pressure / Dew point / Relative humidity
9.  `WSPM` (m/s) - Wind speed

### 2.3 Data Cleaning & Normalization Rules

1.  **Missing Value Imputation:** Apply forward-fill followed by linear interpolation along the time axis. Do not perform backward-fill from future timesteps to prevent temporal leakage.
2.  **Feature Scaling:** Apply Min-Max Normalization to scale all features into the range \[0.0, 1.0\].
      * *Formula:* `x_norm = (x - x_min) / (x_max - x_min)`
      * *Constraint:* `x_min` and `x_max` MUST be calculated strictly using the Training Set only.
3.  **Data Partitioning:** Chronological split (Strictly non-random to respect time-series integrity):
      * **Training Set:** First 70% of chronological sequence
      * **Validation Set:** Middle 10% of chronological sequence
      * **Test Set:** Final 20% of chronological sequence

-----

## 3\. Graph Structure & Topology Specification

### 3.1 Geographic Adjacency Matrix (A)

The spatial relationships between stations are encoded via a static, distance-thresholded adjacency matrix A of dimension \[N, N\].

1.  **Distance Metric:** Calculate pairwise Haversine Geographic Distance d(i, j) in kilometers between station coordinates (latitude, longitude).
2.  **Threshold Rule:** 30.0 km.
      * `A_(i,j) = 1.0` if `d(i, j) <= 30.0 km` and `i != j`
      * `A_(i,j) = 0.0` if `d(i, j) > 30.0 km` and `i != j`
3.  **Self-Loops:** Add identity matrix I\_N (`A_(i,i) = 1.0` for all i in \[1..N\]).

### 3.2 PyTorch Geometric Edge Representation

Convert adjacency matrix A into sparse COO edge index format `edge_index` of shape \[2, E\], where E is the total number of valid directed edges (including self-loops).

-----

## 4\. Module Architectural Specifications & Formulations

### Module 1: Interpretable Feature Attention (Input Layer)

  * **Objective:** Dynamically compute importance weights alpha in range \[0, 1\] for each of the F input features across historical timesteps before spatial aggregation.
  * **Input Shape:** `[B, N, L, F]`
  * **Operation:**
    1.  Pass input tensor through a Linear Projection layer followed by a Sigmoid activation function to obtain feature attribution weights:
        `alpha = Sigmoid(Linear_f(X))` where `Linear_f` maps input dimension F to output dimension F.
    2.  Perform element-wise multiplication (Hadamard product) between raw input X and attention weights alpha:
        `X_attn = X * alpha`
  * **Output Shapes:**
      * Weighted Feature Tensor: `[B, N, L, F]`
      * Feature Attention Weights: `[B, N, L, F]` (Retained for model interpretability/attribution analysis)

### Module 2: Spatial Graph Attention Network (GAT Module)

  * **Objective:** Extract spatial interactions among neighboring stations based on the geographic edge topology.
  * **Input Shape:** Reshaped spatial feature tensor `[B * L * N, F]` and `edge_index` `[2, E]`.
  * **Operation:**
    1.  For each node i and its neighbor j in Neighborhood(i):
        `e_(i,j) = LeakyReLU(a_vec^T * [W * h_i || W * h_j])`
    2.  Compute normalized spatial attention coefficients using Softmax over neighbors:
        `alpha_(i,j) = exp(e_(i,j)) / sum_(k in Neighborhood(i)) exp(e_(i,k))`
    3.  Aggregate neighbor features:
        `h_i_prime = ReLU( sum_(j in Neighborhood(i)) alpha_(i,j) * W * h_j )`
    4.  Multi-Head Attention: Use K = 2 attention heads and average or project outputs to shape `[B * L * N, H_spatial]`.
  * **Output Shape:** Reshaped sequence tensor for GRU: `[B * N, L, H_spatial]`

### Module 3: Temporal Gated Recurrent Unit (GRU Module)

  * **Objective:** Capture sequential time dependencies across historical window L from the spatial representations.
  * **Input Shape:** `[B * N, L, H_spatial]`
  * **Operation:**
    Standard GRU gating equations for timestep t in \[1..L\]:
      * Update Gate: `z_t = Sigmoid(W_z * h_spatial_t + U_z * h_(t-1) + b_z)`
      * Reset Gate: `r_t = Sigmoid(W_r * h_spatial_t + U_r * h_(t-1) + b_r)`
      * Candidate State: `h_tilde_t = Tanh(W_h * h_spatial_t + U_h * (r_t * h_(t-1)) + b_h)`
      * Final Hidden State: `h_t = (1 - z_t) * h_(t-1) + z_t * h_tilde_t`
  * **Extraction:** Extract the final hidden state at step L (`h_L`).
  * **Output Shape:** `[B * N, H_temporal]`

### Module 4: Prediction Head (MLP Regressor)

  * **Objective:** Map the combined spatio-temporal representation to the continuous target PM2.5 prediction.
  * **Input Shape:** `[B * N, H_temporal]`
  * **Operation:**
    1.  Fully Connected Layer 1: `Linear(H_temporal -> 32)` followed by `ReLU()`
    2.  Fully Connected Layer 2: `Linear(32 -> 1)`
    3.  Reshape output vector from `[B * N, 1]` to `[B, N, 1]`.
  * **Output Shape:** `[B, N, 1]` (Predicted PM2.5 concentration for step t+1 or horizon h)

-----

## 5\. Production-Ready PyTorch Implementation

``` python
import torch
import torch.nn as nn
from torch_geometric.nn import GATConv

class FeatureAttention(nn.Module):
    """
    Module 1: Interpretable Feature Attention Layer
    Learns dynamic importance weights for each input feature dimension.
    """
    def __init__(self, num_features):
        super(FeatureAttention, self).__init__()
        self.attn_mlp = nn.Sequential(
            nn.Linear(num_features, num_features),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x shape: [B, N, L, F]
        weights = self.attn_mlp(x) # [B, N, L, F]
        x_weighted = x * weights
        return x_weighted, weights


class SpatialGATModule(nn.Module):
    """
    Module 2: Graph Attention Network (GAT) for Spatial Feature Extraction
    """
    def __init__(self, in_features, hidden_dim, heads=2):
        super(SpatialGATModule, self).__init__()
        self.gat = GATConv(
            in_channels=in_features,
            out_channels=hidden_dim,
            heads=heads,
            concat=False,
            dropout=0.1
        )
        self.relu = nn.ReLU()

    def forward(self, x, edge_index):
        # x shape: [B * L * N, F]
        out = self.gat(x, edge_index) # [B * L * N, hidden_dim]
        return self.relu(out)


class CIST_GNN(nn.Module):
    """
    Complete CIST-GNN Model Architecture (Chauhan et al., 2026)
    """
    def __init__(self, num_features=9, hidden_dim=64, gru_units=64, gat_heads=2):
        super(CIST_GNN, self).__init__()
        self.num_features = num_features
        self.hidden_dim = hidden_dim
        self.gru_units = gru_units

        # 1. Feature Attention
        self.feature_attention = FeatureAttention(num_features=num_features)

        # 2. Spatial GAT Layer
        self.spatial_gat = SpatialGATModule(
            in_features=num_features,
            hidden_dim=hidden_dim,
            heads=gat_heads
        )

        # 3. Temporal GRU Layer
        self.temporal_gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=gru_units,
            batch_first=True
        )

        # 4. Regression Head
        self.prediction_head = nn.Sequential(
            nn.Linear(gru_units, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x, edge_index):
        """
        Forward pass for CIST-GNN.
        Inputs:
            x: Tensor of shape [B, N, L, F]
            edge_index: Graph edge indices of shape [2, E]
        Outputs:
            predictions: Tensor of shape [B, N, 1]
            attn_weights: Feature importance weights of shape [B, N, L, F]
        """
        B, N, L, F = x.shape

        # Step 1: Feature Attention
        x_attn, attn_weights = self.feature_attention(x) # [B, N, L, F]

        # Step 2: Spatial Feature Extraction via GAT
        # Reshape [B, N, L, F] to [(B * L * N), F] to apply GAT across all nodes and time steps
        x_gat_input = x_attn.view(B * L * N, F)
        spatial_features = self.spatial_gat(x_gat_input, edge_index) # [(B * L * N), hidden_dim]

        # Step 3: Reshape back for Temporal Processing: [B * N, L, hidden_dim]
        # Reshape strategy: Group by node sequence over time
        spatial_features_seq = spatial_features.view(B, L, N, self.hidden_dim)
        spatial_features_seq = spatial_features_seq.permute(0, 2, 1, 3).contiguous() # [B, N, L, hidden_dim]
        spatial_features_seq = spatial_features_seq.view(B * N, L, self.hidden_dim) # [B * N, L, hidden_dim]

        # Step 4: Temporal GRU Processing
        gru_out, _ = self.temporal_gru(spatial_features_seq) # [B * N, L, gru_units]
        h_last = gru_out[:, -1, :] # Extract last sequence step: [B * N, gru_units]

        # Step 5: Regression Prediction
        raw_pred = self.prediction_head(h_last) # [B * N, 1]
        predictions = raw_pred.view(B, N, 1) # Reshape to [B, N, 1]

        return predictions, attn_weights

```

-----

## 6\. Training Protocol & Hyperparameters

To accurately replicate the empirical results of Chauhan et al. (2026), the training configuration must strictly adhere to the following setup:

### 6.1 Hyperparameter Matrix

| Parameter Name        | Value / Specification                               |
| :-------------------- | :-------------------------------------------------- |
| **Optimizer**         | Adam (`torch.optim.Adam`)                           |
| **Learning Rate**     | `1e-3` (0.001)                                      |
| **Weight Decay (L2)** | `1e-5`                                              |
| **Loss Function**     | Mean Squared Error (`nn.MSELoss()`)                 |
| **Batch Size**        | 32 or 64                                            |
| **Max Epochs**        | 150                                                 |
| **Early Stopping**    | Patience = 10 epochs (monitored on Validation Loss) |
| **GAT Heads**         | 2                                                   |
| **GAT Hidden Dim**    | 64                                                  |
| **GRU Hidden Units**  | 64                                                  |

### 6.2 Evaluation Metrics Formulations

Evaluate model predictions on unscaled (inverse Min-Max scaled) values in original units (µg/m³):

1.  **Mean Absolute Error (MAE):**
    `MAE = (1 / M) * sum(|y_true - y_pred|)`
2.  **Root Mean Squared Error (RMSE):**
    `RMSE = sqrt( (1 / M) * sum((y_true - y_pred)^2) )`
3.  **Coefficient of Determination (R^2 Score):**
    `R^2 = 1.0 - ( sum((y_true - y_pred)^2) / sum((y_true - y_mean)^2) )`

-----

## 7\. Extension Architecture: Future Weather Forecast Fusion (Thesis Novelty)

For your thesis contribution, CIST-GNN is extended by fusing operational **Future Meteorological Forecasts** (`W_future`) and **Calendar Context** (`C_target`) prior to the final prediction head.

### 7.1 Data Flow Pipeline Extension

``` 
Historical Input Tensor X [B, N, L, F] ──► [Feature Attention + GAT + GRU] ──► H_hist [B*N, 64]
                                                                                      │
Future Weather Forecasts [B, N, Horizon, F_w] ──► [Future Weather Encoder] ──► Z_fut  [B*N, 32]
                                                                                      │
Target Calendar Features [B, N, F_cal] ────────► [Calendar Embedding] ──────► C_emb  [B*N, 16]
                                                                                      │
                                                                                      ▼
                                                                           [Concat Fusion Layer]
                                                                                      │
                                                                                      ▼
                                                                           [Prediction Head MLP]
                                                                                      │
                                                                                      ▼
                                                                           [Predicted PM2.5 Tensor]

```

### 7.2 Extended PyTorch Module Implementation

``` python
class CIST_GNN_FutureFusion(nn.Module):
    """
    Thesis Novelty Extension: CIST-GNN with Future Meteorological Forecast Fusion
    """
    def __init__(self, num_features=9, future_weather_dim=4, calendar_dim=3, 
                 hidden_dim=64, gru_units=64, forecast_horizon=1):
        super(CIST_GNN_FutureFusion, self).__init__()
        
        # Base CIST-GNN Backbone
        self.cist_gnn_base = CIST_GNN(
            num_features=num_features,
            hidden_dim=hidden_dim,
            gru_units=gru_units
        )
        
        # Future Weather Encoder
        self.future_encoder = nn.Sequential(
            nn.Linear(future_weather_dim * forecast_horizon, 32),
            nn.ReLU(),
            nn.Linear(32, 32)
        )
        
        # Calendar Context Embedding
        self.calendar_encoder = nn.Sequential(
            nn.Linear(calendar_dim, 16),
            nn.ReLU()
        )
        
        # Extended Prediction Head: Input size = GRU (64) + Future Weather (32) + Calendar (16) = 112
        fusion_input_dim = gru_units + 32 + 16
        self.extended_prediction_head = nn.Sequential(
            nn.Linear(fusion_input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x_hist, edge_index, w_future, c_calendar):
        """
        Inputs:
            x_hist: Historical observations [B, N, L, F]
            edge_index: Graph edge structure [2, E]
            w_future: Operationally available weather forecasts [B, N, Horizon, F_w]
            c_calendar: Cyclical calendar features for target time [B, N, F_cal]
        Outputs:
            predictions: Extended PM2.5 predictions [B, N, 1]
        """
        B, N, L, F = x_hist.shape
        
        # 1. Extract Historical Spatio-Temporal Representation from Base Model
        # Intercept output before prediction head
        x_attn, _ = self.cist_gnn_base.feature_attention(x_hist)
        x_gat = self.cist_gnn_base.spatial_gat(x_attn.view(B * L * N, F), edge_index)
        
        seq_features = x_gat.view(B, L, N, self.cist_gnn_base.hidden_dim).permute(0, 2, 1, 3).contiguous()
        seq_features = seq_features.view(B * N, L, self.cist_gnn_base.hidden_dim)
        
        gru_out, _ = self.cist_gnn_base.temporal_gru(seq_features)
        h_hist = gru_out[:, -1, :] # [B * N, 64]
        
        # 2. Encode Future Weather Forecasts
        w_fut_flat = w_future.view(B * N, -1) # Flatten horizon features: [B * N, Horizon * F_w]
        z_fut = self.future_encoder(w_fut_flat) # [B * N, 32]
        
        # 3. Encode Calendar Features
        c_cal_flat = c_calendar.view(B * N, -1) # [B * N, F_cal]
        c_emb = self.calendar_encoder(c_cal_flat) # [B * N, 16]
        
        # 4. Perform Representation Fusion
        fusion_vector = torch.cat([h_hist, z_fut, c_emb], dim=-1) # [B * N, 112]
        
        # 5. Output Prediction
        raw_pred = self.extended_prediction_head(fusion_vector) # [B * N, 1]
        predictions = raw_pred.view(B, N, 1) # [B, N, 1]
        
        return predictions

```

-----

## 8\. Data Leakage Enforcement Checklist

When implementing the data pipeline for both baseline CIST-GNN and the Future Fusion extension, automated checks must verify:

1.  **Temporal Alignment:** At prediction origin time t, `w_future` MUST only contain forecast runs issued and available at or before time t (`forecast_issued_at <= t`).
2.  **No Future Actuals:** The actual observed weather at target time `t+h` MUST NOT be passed into `w_future` during operational evaluation.
3.  **Scaler Fitting:** Min-Max scalers MUST be fit exclusively on the Training split.
4.  **Target Isolation:** The target continuous variable (`PM2.5` at target time `t+h`) MUST be completely masked out from all input features at origin t.
