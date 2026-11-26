# CIST-GNN Replication (Chauhan et al., 2026, *Scientific Reports*)

PyTorch & PyTorch Geometric replication of **CIST-GNN** (*Interpretable Spatio-Temporal Graph Neural Networks for Air Quality Prediction under Real-World Multi-Station Monitoring Data*, Chauhan et al., 2026) on the **UCI Beijing Multi-Site Air Quality Dataset (2013–2017)**, complete with an **interactive Streamlit web dashboard** and **automatic 300-DPI PNG thesis figures** (Figures 1, 5, 6, 7).

## Paper-Exact Architecture & Hyperparameters

Aligned directly to the published PDF (Sections 3–5, Table 3, Figures 1–2 & 7, Appendix B):

| Component | Paper Specification | Default in Repo |
| :--- | :--- | :--- |
| **Input Tensor** | $X \in \mathbb{R}^{N \times T \times F}$ ($N=12$, $T=12$, $F=9$) | `[B, 12, 12, 9]` |
| **Feature Order (Fig. 7)** | `PM2.5, PM10, NO2, CO, SO2, O3, TEMP, RH, WSPM` | `RH` derived from `TEMP` & `DEWP` (also supports `DEWP`, `PRES`) |
| **Missing Value Imputation (Sec. 4.2)** | Linear interpolation + bidirectional boundary fill (no neighbor imputation) | Per-split `linear_bidirectional` (zero cross-split leakage) |
| **Normalization (Sec. 4.2)** | Z-score using Training Set `mean` & `std` only | `TrainOnlyStandardScaler` (`scaler_type: "standard"`) |
| **Graph Topology (Sec. 4.4 & Fig. 1)** | Haversine distance $d(i,j) < 30\text{ km}$ + self-loops | `N=12` nodes, `35` undirected (`82` directed incl. self-loops) |
| **Stage 1: Feature Attention (Eq. 7–8)** | `Linear(F, F) -> Softmax(dim=-1)`, $X' = \alpha \odot X$ ($\sum \alpha_i = 1$) | `FeatureAttention(activation="softmax")` |
| **Stage 2: Spatial GAT (Sec. 4.6 & Table 3)** | `4` heads, `hidden_dim=128`, `dropout=0.2` | `SpatialGATModule` with block-diagonal batched snapshots |
| **Stage 3: Temporal GRU (Sec. 4.7 & Table 3)** | `hidden_size=128`, final hidden state $h_T$ | `nn.GRU(128, 128, batch_first=True)` |
| **Stage 4: Prediction Layer (Eq. 16 & Fig. 2)** | $\hat{y} = W h_T + b$ | Single `nn.Linear(128, 1)` |
| **Optimizer & Training (Table 3 & App. B)** | `Adam`, `lr=0.0005`, `weight_decay=1e-5`, `MSELoss`, `batch_size=32`, `max_epochs=150`, `patience=20` | Exact match in `configs/beijing_baseline.yaml` |

**Paper Benchmark Target (Table 4, Test Set):** $R^2 = 93.23\%$, $\text{MAE} = 12.08\,\mu\text{g/m}^3$, $\text{RMSE} = 21.66\,\mu\text{g/m}^3$.

## Quickstart (PowerShell)

Selalu pastikan terminal berada di folder proyek terlebih dahulu:

```powershell
Set-Location D:\projects\ChauhanReplica
```

### 1. Buka Web Dashboard Interaktif (Streamlit)

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

Di dalam web dashboard kamu bisa langsung:
- Melihat perbandingan metrik (`R²`, `MAE`, `RMSE`) melawan Table 4 & Table 6 paper Chauhan
- Mengeksplorasi **Graf 12 Stasiun (Fig. 1)**, **Kurva Training (Fig. 5)**, **Prediksi vs Aktual per Stasiun (Fig. 6)**, dan **Feature Attention (Fig. 7)**
- Mengunduh grafik **300 DPI PNG** siap tempel ke Word/tesis
- Mengunduh dataset UCI Beijing dan menjalankan training langsung lewat tombol di browser

### 2. Jalankan Training & Ekspor Grafik via Terminal (Opsional)

```powershell
# Download & ekstrak 12 file PRSA_Data_*.csv
.\.venv\Scripts\python.exe scripts/download_beijing.py --output-dir data/beijing

# Training Full CIST-GNN sesuai Table 3 paper (otomatis membuat 4 PNG 300 DPI di outputs/.../figures/)
.\.venv\Scripts\python.exe scripts/train_baseline.py --config configs/beijing_baseline.yaml

# Buat ulang grafik PNG 300 DPI untuk stasiun tertentu (misal Station 3 = Dongsi)
.\.venv\Scripts\python.exe scripts/plot_results.py --run-dir outputs/beijing_baseline --station 3 --steps 200
```

### 3. Reproduksi Ablation Study (Table 5 & Table 6 Paper)

```powershell
.\.venv\Scripts\python.exe scripts/train_baseline.py --variant full --output-dir outputs/ablation_full
.\.venv\Scripts\python.exe scripts/train_baseline.py --variant without_gat --output-dir outputs/ablation_no_gat
.\.venv\Scripts\python.exe scripts/train_baseline.py --variant without_gru --output-dir outputs/ablation_no_gru
.\.venv\Scripts\python.exe scripts/train_baseline.py --variant without_feature_attention --output-dir outputs/ablation_no_fa
```

### 4. Jalankan Unit Test & Anti-Leakage Test

```powershell
.\.venv\Scripts\pytest.exe -v
```
