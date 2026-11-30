# PROJECT CONTEXT & AGENT HANDOFF — CIST-GNN Replication & Yogyakarta Extension

**Last Updated:** 2026-11-30  
**Workspace Root:** `D:\Zufar\projects\chauhanreplica`  
**Base Paper (PDF in repo root):** *Interpretable Spatio-Temporal Graph Neural Networks for Air Quality Prediction under Real-World Multi-Station Monitoring Data* — Aman Chauhan, Gautam Kumar, & Harish Kumar Shakya (2026, *Scientific Reports*, DOI: `10.1038/s41598-026-66494-1`).

This document gives any incoming AI agent or collaborator full context on the project architecture, every change made so far, datasets, verified experimental results, known caveats, and next steps.

---

## 1. High-Level Purpose & Thesis Context

This project serves **two connected goals** for the user's thesis:
1. **Exact Baseline Replication (Chauhan et al., 2026):** Reproduce the CIST-GNN model (`Feature Attention -> Multi-Head GAT -> GRU -> Linear Head`) on the **UCI Beijing Multi-Site Air Quality Dataset (2013–2017, 12 stations, 420,768 records)** with automated anti-leakage enforcement, 4 ablation variants (Tables 5–6), 300-DPI thesis figure exports (Figures 1, 5, 6, 7), and an interactive Streamlit dashboard.
2. **Yogyakarta Case Study & Thesis Novelty Extension (`CIST_GNN_FutureFusion`):**
   - Test cross-city transfer of the Beijing-trained CIST-GNN on a **locally scraped Yogyakarta 3-station dataset** (`data/scrapped/`: `BMKG Sleman`, `DTETI UGM`, `Amaranta Prambanan`) via both **Zero-Shot Transfer** and **Fine-Tuning**.
   - Extend CIST-GNN (`src/cist_gnn/models/future_fusion.py`) to fuse **operational Future Meteorological Forecasts** (`Open-Meteo` hourly 0–72h & `BMKG` 3-hourly in `data/scrapped/02_weather_forecast/`) and **Calendar Context** without temporal leakage.

---

## 2. Environment, Hardware & Quick Commands

- **OS:** Windows (PowerShell)
- **GPU:** NVIDIA GeForce RTX 3060 (12 GB VRAM)
- **Virtual Environment:** `.venv/` (Python `3.12.10`)
- **Key Installed Packages:** `torch==2.14.1+cu126` (`CUDA: True`), `torch-geometric==2.8.1`, `streamlit==1.67.0`, `plotly==7.2.0`, `matplotlib==3.11.2`, `pandas==3.1.1`, `numpy==2.5.5`, `pytest==9.2.0`, editable package `cist-gnn==0.1.0`.

### Standard Commands (run from `D:\Zufar\projects\chauhanreplica`)
```powershell
# Run full unit & smoke test suite (currently 32/32 PASSED)
.\.venv\Scripts\pytest.exe -v

# Launch interactive Streamlit Dashboard (Beijing + Yogyakarta modes) on http://localhost:8501
.\.venv\Scripts\streamlit.exe run app.py

# Train paper-exact Full CIST-GNN on UCI Beijing (GPU ~5 min, auto-exports 4 PNGs @ 300 DPI)
.\.venv\Scripts\python.exe scripts/train_baseline.py --config configs/beijing_baseline.yaml

# Run Beijing Ablation Studies (Table 5 & Table 6)
.\.venv\Scripts\python.exe scripts/train_baseline.py --variant without_gat --output-dir outputs/ablation_no_gat
.\.venv\Scripts\python.exe scripts/train_baseline.py --variant without_gru --output-dir outputs/ablation_no_gru
.\.venv\Scripts\python.exe scripts/train_baseline.py --variant without_feature_attention --output-dir outputs/ablation_no_fa

# Evaluate Beijing-trained model on Yogyakarta scraped data (Zero-Shot & Fine-Tune)
.\.venv\Scripts\python.exe scripts/evaluate_jogja.py --mode zeroshot
.\.venv\Scripts\python.exe scripts/evaluate_jogja.py --mode finetune

# Run BAB 3 Yogyakarta Future Weather Fusion Suite (Open-Meteo primary + BMKG S1)
.\.venv\Scripts\python.exe scripts/run_jogja_fusion.py --weather-provider open_meteo --horizons 1 3 6 12 24 --seeds 42 43 44 --output-dir outputs/jogja_fusion_open_meteo
.\.venv\Scripts\python.exe scripts/run_jogja_fusion.py --weather-provider bmkg --horizons 3 6 12 --seeds 42 43 44 --output-dir outputs/jogja_fusion_bmkg_s1

# Regenerate the 8-page A4 PDF report summarizing all 3 experiments (reads live outputs/)
.\.venv\Scripts\python.exe scripts/generate_report_pdf.py
```

---

## 3. Repository Architecture & File Map

```text
chauhanreplica/
├── app.py                                # Interactive 6-tab Streamlit dashboard (Beijing & Jogja mode switcher)
├── configs/
│   └── beijing_baseline.yaml             # Paper-exact Chauhan (2026) hyperparameters (Table 3 & App. B)
├── scripts/
│   ├── download_beijing.py               # CLI downloader/extractor for UCI Beijing zip
│   ├── train_baseline.py                 # CLI trainer for Beijing & synthetic CIST-GNN + ablations
│   ├── evaluate_jogja.py                 # CLI Zero-Shot & Fine-Tuning evaluator on Yogyakarta data/scrapped
│   └── plot_results.py                   # CLI 300-DPI PNG figure generator from any outputs/<run>/ dir
├── src/cist_gnn/
│   ├── config.py                         # Typed dataclasses & YAML loader
│   ├── data/                             # [RECONSTRUCTED & EXTENDED]
│   │   ├── stations.py                   # BEIJING_STATIONS (12) & JOGJA_STATIONS (3) metadata/coords
│   │   ├── preprocessing.py              # Magnus RH, per-split imputation, TrainOnlyStandard/MinMax scalers
│   │   ├── dataset.py                    # SlidingWindowSpatioTemporalDataset, DataLoaders, synthetic gen
│   │   ├── download.py                   # UCI Beijing zip downloader (handles nested zip)
│   │   └── jogja.py                      # Yogyakarta scraped CSV loader, km/h->m/s conversion, zero-shot/split prep
│   ├── graph/
│   │   └── topology.py                   # Haversine matrix, d < 30km adjacency, COO edge_index, block-diag batching
│   ├── models/
│   │   ├── cist_gnn.py                   # FeatureAttention, SpatialGATModule, CIST_GNN (with encode() & 4 ablations)
│   │   └── future_fusion.py              # [NEW] CIST_GNN_FutureFusion thesis extension (Spec Sec 7)
│   ├── training/
│   │   ├── metrics.py                    # Unscaled MAE, RMSE, R^2 (overall & per-station)
│   │   └── trainer.py                    # BaselineTrainer, EarlyStopping, artifact & prediction export
│   ├── utils/
│   │   ├── seed.py                       # seed_everything(), resolve_device()
│   │   └── leakage.py                    # verify_baseline_no_leakage() & verify_future_fusion_no_leakage()
│   └── visualization/
│       └── plots.py                      # 300-DPI Matplotlib exporters (Fig 1 Beijing/Jogja, Fig 5, Fig 6, Fig 7)
├── tests/                                # 32 unit & smoke tests (ALL PASSING)
│   ├── test_graph.py
│   ├── test_model.py
│   ├── test_preprocessing_and_leakage.py
│   ├── test_training_smoke.py
│   ├── test_plots.py
│   ├── test_future_fusion.py             # [NEW]
│   └── test_jogja.py                     # [NEW]
├── data/                                 # Git-ignored (/data/)
│   ├── beijing/                          # 12 PRSA_Data_*.csv files (UCI Beijing 2013-2017)
│   └── scrapped/                         # Scraped Yogyakarta dataset (PM2.5 obs + Open-Meteo + BMKG + metadata)
├── outputs/                              # Git-ignored (/outputs/)
│   ├── beijing_baseline/                 # Trained Beijing checkpoint, metrics, attributions, predictions, 4 PNGs
│   ├── jogja_zeroshot_beijing/           # Zero-shot evaluation of Beijing model on Jogja + 3 PNGs
│   └── jogja_finetuned_beijing/          # Fine-tuned Beijing model on Jogja + 4 PNGs
├── spec.md                               # Initial architectural blueprint & FutureFusion spec
├── README.md                             # Project quickstart
├── PROJECT_CONTEXT.md                    # This handoff document
└── Chauhan (2026) - ...pdf               # Full 21-page published paper PDF
```

---

## 4. Chronological Log of Everything Done So Far

1. **Initial Codebase Audit & Critical Bug Discovery:**
   - Discovered `.gitignore` contained `data/` (without leading slash), which caused Git to ignore `src/cist_gnn/data/` on initial commits (`ee400fe`, `fd35618`). All scripts, tests, and `app.py` were missing `cist_gnn.data.*`.
   - Fixed `.gitignore` to use root-anchored rules (`/data/`, `/beijingdata/`, `/outputs/`, `/checkpoints/`) so `src/cist_gnn/data/` is properly tracked.

2. **Full Reconstruction of `src/cist_gnn/data/`:**
   - Rebuilt `stations.py`, `preprocessing.py`, `dataset.py`, `download.py`, and `__init__.py` matching every import contract, paper equation, and unit test.
   - Verified 12 Beijing station coordinates yield **exact paper Figure 1 topology**: `N = 12` nodes, `35` undirected edges, `82` directed edges (including self-loops) at Haversine $d < 30.0\text{ km}$.

3. **Implementation of Thesis Novelty Module (`CIST_GNN_FutureFusion`):**
   - Implemented `CIST_GNN_FutureFusion` in `src/cist_gnn/models/future_fusion.py` wrapping `CIST_GNN.encode()` (preserving proper block-diagonal batched GAT edges) + `future_encoder` (`[B, N, Horizon, F_w]`) + `calendar_encoder` (`[B, N, F_cal]`) -> `extended_prediction_head`.
   - Added `verify_future_fusion_no_leakage()` in `src/cist_gnn/utils/leakage.py` enforcing `forecast_issued_at <= origin`, `target > origin`, and no future observed actuals leakage.
   - Added `tests/test_future_fusion.py`.

4. **CUDA Virtual Environment & Beijing Dataset Setup:**
   - Created `.venv` with Python 3.12.10, installed PyTorch `2.14.1+cu126` (GPU CUDA active on RTX 3060) + all dependencies in editable mode (`pip install -e ".[dev]"`).
   - Copied all 12 `PRSA_Data_*.csv` files from `beijingdata/PRSA2017_Data_20130301-20170228/PRSA_Data_20130301-20170228/` into `data/beijing/` (`35,064` aligned hourly steps × 12 stations = `420,768` records). Note: `beijingdata/data.csv` and `test.csv` are unrelated OHLCV stock files—do not use them.

5. **Full Beijing Baseline Training (GPU RTX 3060):**
   - Ran `scripts/train_baseline.py --config configs/beijing_baseline.yaml`.
   - Converged cleanly with Early Stopping at Epoch 56 (**Best Epoch = 36**, `best val_mse = 0.117843`).
   - Saved checkpoint, metrics, attributions, predictions, and 4 publication-grade 300-DPI PNGs in `outputs/beijing_baseline/`.

6. **Line-by-Line Audit Against Published PDF (`Chauhan (2026) ...pdf`):**
   - Verified 100% alignment on dataset, 9-feature order (Fig. 7), per-split linear bidirectional imputation, Z-score train-only scaling, exact Figure 1 graph (every single node & edge matches PDF p. 9), Softmax Feature Attention (Eq. 7–8), 4-head GAT hidden=128 dropout=0.2 (Table 3), GRU hidden=128 (Eq. 12–15), Linear head (Eq. 16), MSELoss, Adam `lr=0.0005`, `wd=1e-5`, `batch_size=32`, `patience=20`, and exact Figure 6 actual PM2.5 test window waveform!
   - Documented **3 known/intentional differences**:
     1. **Split & Early Stopping:** Paper Sec 4.11 & Fig. 5 used 80/20 and appear to monitor test metrics for early stopping (Ep 83/103); our implementation uses **70% train / 10% val / 20% test** (same final 20% test window!) with strict zero test-set leakage.
     2. **Table 4 Standalone Baselines (`ARIMA, RF, SVR, LSTM, GRU`):** Paper benchmark values are shown in dashboard comparison tables, while standalone trainers for those non-GNN baselines & Fig. 4 bar chart are not yet coded. (Note: Paper Table 4 and Fig. 4 have minor internal discrepancies; repo follows Table 4 values matching Sec. 5.3 & 7.)
     3. **Fig. 1 Beijing Label Overlap:** Polished label offsets in `plots.py` so `Wanshouxigong` and `Tiantan` no longer collide.

7. **Yogyakarta Scraped Dataset Integration (`data/scrapped`) & Transfer Experiments:**
   - Profiled `data/scrapped/` (`01_pm25_observed/`, `02_weather_forecast/open_meteo/`, `02_weather_forecast/bmkg/`, `03_metadata/`).
   - **Critical unit catch:** IQAir `wind_speed_source` is in **km/h** (verified against Open-Meteo `wind_speed_10m_ms`). `src/cist_gnn/data/jogja.py` divides `wind_speed_source` by `3.6` to match Beijing's `WSPM` (m/s).
   - Built `src/cist_gnn/data/jogja.py`, `JOGJA_STATIONS` in `stations.py`, `scripts/evaluate_jogja.py`, multi-dataset `plot_station_graph(..., dataset="jogja")` with edge distance labels (`4.36 km`, `14.72 km`, `17.22 km`), and `tests/test_jogja.py`.
   - Ran both **Zero-Shot Transfer** (`outputs/jogja_zeroshot_beijing`) and **Fine-Tuning** (`outputs/jogja_finetuned_beijing`) using the Beijing-pretrained checkpoint (`outputs/beijing_baseline/best_model.pt`).

8. **Upgraded Streamlit Dashboard (`app.py`) with Dataset Mode Switcher:**
   - Added sidebar radio switcher: **🇨🇳 Beijing (UCI 12 Stasiun — Paper)** vs **🇮🇩 Yogyakarta (Scrapped 3 Stasiun)**.
   - Auto-filters `outputs/` runs by dataset metadata, renders dataset-appropriate graphs, benchmarks (Chauhan Table 4/6 vs Jogja Zero-Shot/Fine-Tuned/Persistence), WIB timestamps on Jogja plots, color-coded observed vs unobserved features in Tab 5, and dataset-specific runner forms in Tab 6.
   - Verified `pytest -v` passes **32/32 tests**.

---

## 5. Datasets Inventory & Key Technical Notes

### A. UCI Beijing (`data/beijing/`)
- **Files:** 12 `PRSA_Data_*_20130301-20170228.csv`
- **Aligned Span:** `2013-03-01 00:00` → `2017-02-28 23:00` (`35,064` hours × 12 stations = `420,768` records)
- **Splits (70/10/20):** Train `24,544` hrs (`24,532` windows) | Val `3,506` hrs (`3,494` windows) | Test `7,014` hrs (`7,002` windows)
- **Features (`F=9`):** `PM2.5, PM10, NO2, CO, SO2, O3, TEMP, RH, WSPM` (`RH` computed via Magnus formula from `TEMP` & `DEWP`).

### B. Scraped Yogyakarta (`data/scrapped/`)
- **Metadata:** `data/scrapped/03_metadata/stations_metadata.json` & `data_dictionary.md`
- **Stations (`N=3`, all pairwise `< 30 km` -> complete 3-node graph, 9 directed edges incl. self-loops):**
  - `0`: `BMKG Sleman` (`-7.7310, 110.3540`, `bmkg_sleman_new.csv`, 132 raw rows, 17 `"stale"` flags)
  - `1`: `DTETI UGM` (`-7.7660, 110.3718`, `dteti_ugm_new.csv`, 143 raw rows, 4 `"stale"` flags)
  - `2`: `Amaranta Prambanan` (`-7.7697, 110.5053`, `amaranta_prambanan_new.csv`, 146 raw rows, 0 `"stale"` flags)
- **Aligned Common Continuous Span (as of 2026-11-30):** `2026-11-24 12:00 WIB` → `2026-11-30 18:00 WIB` (`151` continuous hours).
- **Feature Availability (Mapped to 9-Feature Schema):**
  - **Observed (4/9):** `PM2.5` (`pm25_ugm3`, mean ~15–20 µg/m³), `TEMP` (`temperature_source`, 23–32°C), `RH` (`humidity_source`, 57–97%), `WSPM` (`wind_speed_source / 3.6`, converted km/h → m/s).
  - **Unobserved (5/9, 100% NaN in IQAir CSVs):** `PM10`, `NO2`, `CO`, `SO2`, `O3`.
- **Future Weather Forecasts (Available, Not Yet Wired Into Training Loop):**
  - `02_weather_forecast/open_meteo/2026-11/open_meteo_*.csv` (6 daily files, `28,324` rows, hourly `lead_time_hours = 0..72`, has `forecast_issued_at_utc` for strict anti-leakage `forecast_issued_at <= t`).
  - `02_weather_forecast/bmkg/bmkg_2026-11.csv` (3-hourly official BMKG forecasts with `first_seen_at_utc` & `analysis_date_utc`).

---

## 6. Verified Experimental Results Ledger

### A. Beijing Baseline (`outputs/beijing_baseline`) — Full CIST-GNN
- **Training:** RTX 3060 CUDA, stopped at Epoch 56 (Best Epoch = 36, `best val_mse = 0.117843`)
- **Test Set (Unscaled PM2.5, 7,002 windows × 12 stations):**
  - **$R^2$:** **`92.80%`** (Paper Chauhan 2026 Table 4: `93.23%`)
  - **MAE:** **`12.59 µg/m³`** (Paper: `12.08 µg/m³`)
  - **RMSE:** **`22.33 µg/m³`** (Paper: `21.66 µg/m³`)
- **Learned Softmax Feature Attention (Global Mean, sum = 1.0):**
  - `PM10: 0.1935`, `WSPM: 0.1367`, `PM2.5: 0.1210`, `O3: 0.1197`, `TEMP: 0.1004`, `NO2: 0.0994`, `RH: 0.0840`, `CO: 0.0783`, `SO2: 0.0670`.

### B. Yogyakarta Cross-City Transfer (`data/scrapped`, 151 hours)

| Experiment / Baseline | Output Dir | Eval Scope | MAE (µg/m³) | RMSE (µg/m³) | $R^2$ (%) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Zero-Shot (Beijing frozen → Jogja)** | `outputs/jogja_zeroshot_beijing` | All 139 windows × 3 | 21.57 | 22.67 | -680.94% |
| **Zero-Shot (final 20% slice)** | `outputs/jogja_zeroshot_beijing` | 19 windows × 3 | 18.46 | 19.86 | -578.19% |
| **Fine-Tuned (Beijing init → Jogja 65/15/20)** | `outputs/jogja_finetuned_beijing` | 19 windows × 3 | **6.50** | **7.77** | **-3.86%** |
| **Persistence Baseline ($\hat{y}_{t+1} = y_t$)** | *(logged in `test_metrics.json`)* | 19 windows × 3 | 5.08 | 7.47 | +4.01% |

- **Per-Station Fine-Tuned Results:**
  - `BMKG Sleman`: MAE `6.57`, RMSE `7.76`, $R^2 = +16.49\%$
  - `DTETI UGM`: MAE `7.07`, RMSE `8.19`, $R^2 = -135.41\%$ *(low variance / stale readings in final 19h)*
  - `Amaranta Prambanan`: MAE `5.85`, RMSE `7.34`, $R^2 = +10.19\%$
- **Key Scientific Explanation:**
  - Zero-shot exhibits a ~`+21.6 µg/m³` upward bias because the 5 absent pollutant channels (`PM10..O3`) account for **55.8%** of the Beijing model's Feature Attention and neutral-imputing them with Beijing's polluted mean (~105 µg/m³ PM10) pulls predictions toward ~40 µg/m³, compounded by severe temperate-vs-tropical climate domain shift.
  - Fine-tuning on 98 Jogja train hours with a Jogja train-only scaler removes the scale bias and adapts weights (best epoch = 4), slashing MAE by **70%** (`21.57 → 6.50`) and RMSE by **66%** (`22.67 → 7.77`).
  - Further gains require: (1) longer Jogja scraping history (weeks/months instead of 6 days / 151 hours), (2) a native 4-feature or weather-enriched feature set (dropping the 5 dead zero channels), and (3) training **`CIST_GNN_FutureFusion`** with the scraped Open-Meteo/BMKG operational forecasts.

---

## 7. Current Git State & Recent Commits

- **Remote:** `origin` → `https://github.com/zufarhandito/air-quality-models-comparison.git` (`main`)
- **Key Commits:**
  - `7906afa` — `feat: restore cist_gnn.data, add FutureFusion, Jogja transfer pipeline, and multi-dataset dashboard`
  - `df0677c` — `feat: add BAB 3 Yogyakarta Future Weather Fusion suite, Gaussian GAT, DM-FDR stats, and dashboard Mode 3`
  - `34774bc` — `feat: add automated 3-experiment A4 PDF report generator`
  - `71a1f8a` — `feat: add 139h Fine-Tuned timeline and 19h Zero-Shot vs Fine-Tuned overlay plots to PDF report`
- **Intentionally Untracked Locally:** `dokumen_skripsi/` (thesis `.docx` drafts), `Chauhan (2026) - ...pdf` (copyrighted paper PDF), `/data/`, `/beijingdata/`, `/outputs/`.

---

## 8. Mode 3 — Yogyakarta Future Weather Fusion (BAB 3 Full Suite) & PDF Report

Implemented end-to-end according to `dokumen_skripsi/BAB1.docx`, `BAB2_revisi.docx`, and `BAB3.docx`:
- **Pipeline & Strict As-Of Join (`src/cist_gnn/data/jogja_fusion.py`):**
  - 10 uniform local historical features (`PM2.5, TEMP, RH, PRES, WSPM [m/s], WD_SIN, WD_COS, STALE_FLAG, PM25_MASK, WX_MASK`); filters `estimated=True`, causal ffill ONLY for gaps `<= 3h`, **0% test target imputation**, chronological `70/15/15` split with purge gap, Train-only Z-score scaling.
  - 15 future weather features (target-hour + interval trajectory summaries) supporting **Open-Meteo** (primary hourly as-of), **BMKG adm4** (S1 3-hourly as-of), and **Oracle** (S3 non-operational upper bound) + 6 cyclical WIB calendar features.
- **Thesis Model Mapping (`src/cist_gnn/models/thesis_models.py` & `src/cist_gnn/graph/topology.py`):**
  - **Proposed Thesis Models (4 variants):**
    - `B5_CIST_Gauss_Gated` (**Full Proposed "Hero" Model** — Distance-Modulated Gaussian GAT Eq. 3.3 + Calendar-Conditioned Gated Future Weather Fusion Eq. 2.11)
    - `A8_CIST_K3_Gated` (Binary $K_3$ GAT + Gated Fusion)
    - `B5_CIST_Gauss_Concat` (Gaussian GAT + Concatenation Eq. 2.10)
    - `A7_CIST_K3_Concat` (Binary $K_3$ GAT + Concatenation)
  - **Controlled Baselines & Ablations (Tables 3.5–3.6):**
    - `A1_Persistence`, `A2/A3` GRU Lokal (± weather), `A4/A5` GRU Multistasiun (± weather), `B3` CIST-GNN without GAT (± weather), `A6` CIST-GNN $K_3$ Historical, `B5_CIST_Gauss_Hist`.
  - Gaussian distance kernel $\sigma = \text{median distance} = 14.71\text{ km}$: Sleman–UGM `0.957`, UGM–Prambanan `0.607`, Sleman–Prambanan `0.504`; returns `3×3` spatial attention $\alpha_{ij}$.
- **Statistics, Runner & Automated PDF Report (`stats.py`, `run_jogja_fusion.py`, `fusion_plots.py`, `generate_report_pdf.py`):**
  - Multi-seed mean ± std, paired two-sided **Diebold–Mariano** test (Newey–West HAC variance up to lag $h-1$, HLN finite-sample correction) + **Benjamini–Hochberg FDR** ($\alpha=0.05$), S4 interpretability JSON & 300-DPI thesis PNGs.
  - `scripts/generate_report_pdf.py` compiles a publication-grade **8-page A4 PDF** (`outputs/Laporan_Hasil_Eksperimen_CIST_GNN.pdf`) covering all 3 experiments, including the full 139-hour Fine-Tuned timeline (`Train | Val | Test` shaded) and apples-to-apples 19-hour Zero-Shot vs Fine-Tuned overlay.
- **Dashboard Mode 3 (`app.py` + `src/cist_gnn/visualization/dashboard_fusion.py`):**
  - Sidebar radio Mode 3: `🚀 Yogyakarta Future Fusion (Skripsi BAB 3)` with 6 dedicated tabs (H1/H2 Leaderboard + DM/FDR, Multi-Horizon curves, Multi-Model WIB Overlay, S4 Gate $g$ / GAT 3×3 / Feature Attn, Graph $K_3$ vs Gaussian prior, and Browser Runner + 300-DPI PNG downloads).
- **Pilot Suite Verified (`47/47 pytest PASSED`):**
  - `outputs/jogja_fusion_open_meteo` (`h = 1, 3, 6, 12, 24`, 3 seeds) & `outputs/jogja_fusion_bmkg_s1` (`h = 3, 6, 12`, 3 seeds).
  - Key pilot trends (6-day pilot data): Persistence wins short horizons (`h=1,3h`: MAE `7.10, 8.70`); neural models beat Persistence by 2–4 µg/m³ at `h=6,12,24h` (`A5_GRU_Multi_Future` #1 at `h=24h` MAE `8.71` vs Persistence `12.62`); on CIST-GNN, Gated Fusion (`A8/B5g`) consistently beats Historical (`A6`) & Concat (`A7`) for all `h >= 3h` (e.g., `h=12h`: `9.16` vs `9.65`).

## 9. Recommended Next Steps for the Next Agent

1. **Accumulate Longer Jogja Scraping History (Target 1–3 Months / ~2,160h):** Drop updated VPS CSVs into `data/scrapped/` and re-run `scripts/run_jogja_fusion.py` with `--seeds 42 43 44 45 46` and `--horizons 1 3 6 12 24`, plus S1 (`--weather-provider bmkg`), S2 (`--lookback 24`), and S3 (`--weather-provider oracle`), then regenerate `outputs/Laporan_Hasil_Eksperimen_CIST_GNN.pdf`.
2. **Beijing Ablation Suite (Table 5 & 6):** Run `without_gat`, `without_gru`, and `without_feature_attention` on RTX 3060 (~5 min each) to reproduce the full Chauhan (2026) ablation table.
3. **S5 DTETI Sub-Minute Telemetry:** Once internal DTETI UGM telemetry CSV (`pm1, pm10, intra-hour std`) is placed in `data/scrapped/`, add S5 sensitivity loader & runner.
