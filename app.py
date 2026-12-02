"""Interactive Streamlit Dashboard for CIST-GNN Replication (Beijing & Yogyakarta).

Run from D:\\Zufar\\projects\\chauhanreplica:
    .\\.venv\\Scripts\\streamlit.exe run app.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from cist_gnn.data.download import download_beijing_dataset
from cist_gnn.data.stations import (
    BEIJING_STATIONS,
    JOGJA_STATIONS,
    get_beijing_coordinates,
    get_jogja_coordinates,
)
from cist_gnn.graph.topology import build_distance_adjacency
from cist_gnn.training.metrics import compute_regression_metrics
from cist_gnn.visualization.dashboard_fusion import render_jogja_fusion_mode
from cist_gnn.visualization.dashboard_live import render_jogja_live_mode
from cist_gnn.visualization.plots import (
    CHAUHAN_2026_BENCHMARK,
    generate_all_figures,
    plot_prediction_vs_actual,
)

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUTS_ROOT = PROJECT_ROOT / "outputs"
DATA_DIR = PROJECT_ROOT / "data" / "beijing"
_DEFAULT_VPS_DATA = Path("/home/iqair/iqair-collector/data")
_ENV_JOGJA_DIR = os.environ.get("CIST_JOGJA_DATA_DIR", "").strip()
if _ENV_JOGJA_DIR:
    SCRAPPED_DIR = Path(_ENV_JOGJA_DIR)
elif (PROJECT_ROOT / "data" / "scrapped").exists():
    SCRAPPED_DIR = PROJECT_ROOT / "data" / "scrapped"
elif _DEFAULT_VPS_DATA.exists():
    SCRAPPED_DIR = _DEFAULT_VPS_DATA
else:
    SCRAPPED_DIR = PROJECT_ROOT / "data" / "scrapped"

READ_ONLY_MODE = os.environ.get("CIST_READ_ONLY", "0").strip().lower() in ("1", "true", "yes")

st.set_page_config(
    page_title="CIST-GNN — Beijing & Yogyakarta",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* Notion / Markdown-preview monochrome aesthetic */
    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Inter", Helvetica, Arial, sans-serif;
        color: #1F2328;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2.5rem;
        max-width: 1180px;
    }
    h1 {
        font-size: 1.85rem !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em;
        color: #1F2328 !important;
        padding-bottom: 0.35rem;
        border-bottom: 1px solid #EAECEF;
        margin-bottom: 0.4rem !important;
    }
    h2, h3 {
        font-weight: 600 !important;
        letter-spacing: -0.01em;
        color: #1F2328 !important;
    }
    [data-testid="stSidebar"] {
        background-color: #F7F7F5;
        border-right: 1px solid #E5E7EB;
    }
    [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        font-size: 0.85rem !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #656D76 !important;
    }
    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 6px;
        padding: 0.75rem 0.9rem;
    }
    [data-testid="stMetricLabel"] {
        color: #656D76 !important;
        font-size: 0.82rem !important;
    }
    [data-testid="stMetricValue"] {
        color: #1F2328 !important;
        font-size: 1.45rem !important;
        font-weight: 600 !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        border-bottom: 1px solid #E5E7EB;
    }
    .stTabs [data-baseweb="tab"] {
        color: #656D76;
        font-weight: 500;
        padding: 0.45rem 0.75rem;
    }
    .stTabs [aria-selected="true"] {
        color: #1F2328 !important;
        font-weight: 600 !important;
    }
    div[data-testid="stAlert"] {
        background-color: #F6F8FA;
        border: 1px solid #D0D7DE;
        border-radius: 6px;
        color: #1F2328;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_json(path: Path) -> dict | list | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def infer_run_dataset(run_dir: Path) -> str:
    meta = load_json(run_dir / "run_metadata.json")
    if isinstance(meta, dict):
        ds = str(meta.get("dataset", "")).lower()
        if ds in ("beijing", "jogja", "jogja_fusion"):
            return ds
        src = str(meta.get("source", "")).lower()
        if "jogja" in src:
            return "jogja"
    if (run_dir / "fusion_results.json").exists() or "fusion" in run_dir.name.lower():
        return "jogja_fusion"
    if "jogja" in run_dir.name.lower():
        return "jogja"
    return "beijing"


def discover_run_dirs(root: Path, dataset_mode: str | None = None) -> list[Path]:
    if not root.exists():
        return []
    runs = [
        p
        for p in sorted(root.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True)
        if p.is_dir() and (p / "test_metrics.json").exists()
    ]
    if dataset_mode is not None:
        runs = [p for p in runs if infer_run_dataset(p) == dataset_mode]
    return runs


def count_beijing_csvs(data_dir: Path) -> int:
    if not data_dir.exists():
        return 0
    return sum(1 for s in BEIJING_STATIONS if (data_dir / s.csv_filename).exists())


def count_jogja_csvs(scrapped_dir: Path) -> tuple[int, int]:
    obs_count = 0
    if scrapped_dir.exists():
        for s in JOGJA_STATIONS:
            alt = s.csv_filename.replace("_new.csv", ".csv")
            if (
                (scrapped_dir / "01_pm25_observed" / s.csv_filename).exists()
                or (scrapped_dir / "01_pm25_observed" / alt).exists()
                or (scrapped_dir / s.csv_filename).exists()
                or (scrapped_dir / alt).exists()
            ):
                obs_count += 1
    om_count = 0
    for cand in (
        scrapped_dir / "02_weather_forecast" / "open_meteo",
        scrapped_dir / "weather_forecast" / "open_meteo",
        scrapped_dir / "open_meteo",
    ):
        if cand.exists():
            om_count = len(list(cand.rglob("*.csv")))
            break
    return obs_count, om_count


def build_station_graph_plotly(
    dataset_mode: str = "beijing",
    threshold_km: float = 30.0,
) -> tuple[go.Figure, pd.DataFrame]:
    is_jogja = dataset_mode == "jogja"
    stations = JOGJA_STATIONS if is_jogja else BEIJING_STATIONS
    coords = get_jogja_coordinates() if is_jogja else get_beijing_coordinates()
    adj, dist = build_distance_adjacency(coords, threshold_km=threshold_km, add_self_loops=False)
    lats = [c[0] for c in coords]
    lons = [c[1] for c in coords]

    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    mid_x: list[float] = []
    mid_y: list[float] = []
    mid_text: list[str] = []
    for i in range(len(coords)):
        for j in range(i + 1, len(coords)):
            if adj[i, j] > 0:
                edge_x.extend([lons[i], lons[j], None])
                edge_y.extend([lats[i], lats[j], None])
                if is_jogja:
                    mid_x.append(0.5 * (lons[i] + lons[j]))
                    mid_y.append(0.5 * (lats[i] + lats[j]))
                    mid_text.append(f"{dist[i, j]:.2f} km")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(width=2.2 if is_jogja else 1.4, color="#8fa3b0"),
            hoverinfo="none",
            name=f"Edge (d < {threshold_km:.0f} km)",
        )
    )

    if is_jogja and mid_x:
        fig.add_trace(
            go.Scatter(
                x=mid_x,
                y=mid_y,
                mode="text",
                text=mid_text,
                textfont=dict(size=12, color="#2c3e50"),
                hoverinfo="none",
                showlegend=False,
            )
        )

    hover_texts: list[str] = []
    rows: list[dict] = []
    for i, station in enumerate(stations):
        neighbors = [
            f"{j} ({stations[j].name}, {dist[i, j]:.2f} km)"
            for j in range(len(coords))
            if adj[i, j] > 0
        ]
        hover_texts.append(
            f"<b>Node {i}: {station.name}</b><br>"
            f"Lat: {station.latitude:.4f}, Lon: {station.longitude:.4f}<br>"
            f"Jumlah Tetangga (&lt;{threshold_km:.0f} km): {len(neighbors)}"
        )
        rows.append(
            {
                "Node ID": i,
                "Stasiun": station.name,
                "Latitude": station.latitude,
                "Longitude": station.longitude,
                "Derajat (Tetangga)": len(neighbors),
                "Daftar Tetangga": ", ".join(neighbors),
            }
        )

    fig.add_trace(
        go.Scatter(
            x=lons,
            y=lats,
            mode="markers+text",
            text=[f"{i}: {s.name}" for i, s in enumerate(stations)],
            textposition="top center",
            textfont=dict(size=12 if is_jogja else 10, color="#1f2937"),
            hovertext=hover_texts,
            hoverinfo="text",
            marker=dict(
                size=24 if is_jogja else 18,
                color="#16a085" if is_jogja else "#2e86ab",
                line=dict(width=2, color="#0e6655" if is_jogja else "#1b4f72"),
            ),
            name="Stasiun Monitoring",
        )
    )

    title_str = (
        f"Topologi Graf 3 Stasiun Yogyakarta (Haversine d < {threshold_km:.0f} km — Complete Graph)"
        if is_jogja
        else f"Topologi Graf 12 Stasiun Beijing (Haversine d < {threshold_km:.0f} km — Persis Figure 1 Paper)"
    )
    fig.update_layout(
        title=title_str,
        xaxis_title="Longitude (°E)",
        yaxis_title="Latitude (°)" if is_jogja else "Latitude (°N)",
        height=520,
        margin=dict(l=30, r=30, t=55, b=35),
        template="plotly_white",
    )
    return fig, pd.DataFrame(rows)


def main() -> None:
    # Sidebar: Dataset Mode Switcher first!
    live_available = (OUTPUTS_ROOT / "live_jogja" / "latest_forecast.json").exists()
    mode_options = ["jogja_live", "jogja_fusion", "beijing", "jogja"] if live_available else [
        "beijing",
        "jogja",
        "jogja_fusion",
        "jogja_live",
    ]
    with st.sidebar:
        st.header("Mode Dataset & Eksperimen")
        if READ_ONLY_MODE:
            st.caption("Mode Demo Publik (Read-Only)")
        dataset_mode = st.radio(
            "Pilih Mode Aktif",
            options=mode_options,
            format_func=lambda m: {
                "jogja_live": "Live Monitoring & Forecast Jogja",
                "jogja_fusion": "Yogyakarta Future Fusion (BAB 3)",
                "beijing": "Beijing (UCI 12 Stasiun — Paper)",
                "jogja": "Yogyakarta Transfer (Beijing -> Jogja)",
            }[m],
        )

        st.divider()
        selected_run: Path | None = None
        if dataset_mode != "jogja_live":
            st.header("Kontrol Eksperimen")
            runs = discover_run_dirs(OUTPUTS_ROOT, dataset_mode=dataset_mode)

            if runs:
                selected_run = st.selectbox(
                    "Pilih Folder Hasil Eksperimen",
                    options=runs,
                    format_func=lambda p: p.name,
                )
            else:
                st.warning(
                    f"Belum ada folder hasil untuk mode **{dataset_mode}** di `outputs/`. "
                    "Jalankan evaluasi/training di tab **Jalankan & Ekspor**."
                )

            if st.button("Refresh Daftar Hasil", width="stretch"):
                st.rerun()

            st.divider()
        if dataset_mode == "beijing":
            csv_count = count_beijing_csvs(DATA_DIR)
            st.subheader("Status Dataset UCI Beijing")
            if csv_count == 12:
                st.caption(f"Lengkap: {csv_count}/12 CSV tersedia di `data/beijing`")
            else:
                st.caption(f"Tersedia {csv_count}/12 CSV.")
        else:
            obs_count, om_count = count_jogja_csvs(SCRAPPED_DIR)
            st.subheader("Status Dataset Yogyakarta")
            if obs_count == 3:
                st.caption(f"Siap: {obs_count}/3 stasiun PM2.5 · {om_count} file Open-Meteo")
            else:
                st.caption(f"Ditemukan {obs_count}/3 CSV observasi di `{SCRAPPED_DIR}`")

        if selected_run is not None:
            meta = load_json(selected_run / "run_metadata.json")
            if isinstance(meta, dict):
                st.divider()
                st.subheader("Info Run Terpilih")
                info_lines = [
                    f"- **Dataset:** `{meta.get('dataset', dataset_mode)}`",
                    f"- **Mode:** `{meta.get('eval_mode', meta.get('source', '-'))}`",
                    f"- **Varian Model:** `{meta.get('variant', 'full')}`",
                    f"- **Scaler:** `{meta.get('scaler_type', 'standard')}`",
                    f"- **Arsitektur:** `hidden={meta.get('hidden_dim', 128)}`, "
                    f"`heads={meta.get('gat_heads', 4)}`",
                ]
                if "time_range_wib" in meta:
                    info_lines.append(f"- **Rentang Waktu:** `{meta['time_range_wib']}`")
                if "best_epoch" in meta:
                    info_lines.append(
                        f"- **Best Epoch:** `{meta.get('best_epoch', '-')}` / `{meta.get('epochs_ran', '-')}`"
                    )
                st.markdown("\n".join(info_lines))

    # Route Mode 4 to Live Monitoring & Operational Forecast
    if dataset_mode == "jogja_live":
        render_jogja_live_mode(
            outputs_root=OUTPUTS_ROOT,
            project_root=PROJECT_ROOT,
            jogja_data_dir=SCRAPPED_DIR,
            read_only=READ_ONLY_MODE,
        )
        return

    # Route Mode 3 directly to the dedicated BAB 3 Future Weather Fusion dashboard
    if dataset_mode == "jogja_fusion":
        render_jogja_fusion_mode(
            selected_run=selected_run,
            project_root=PROJECT_ROOT,
            outputs_root=OUTPUTS_ROOT,
            scrapped_dir=SCRAPPED_DIR,
            station_graph_builder=build_station_graph_plotly,
            read_only=READ_ONLY_MODE,
        )
        return

    # Main Header
    if dataset_mode == "beijing":
        st.title("CIST-GNN — Beijing (UCI 12 Stasiun)")
        st.caption(
            "Replikasi Paper Chauhan et al. (2026, Scientific Reports) — "
            "*Interpretable Spatio-Temporal Graph Neural Networks for Air Quality Prediction*"
        )
    else:
        st.title("CIST-GNN — Yogyakarta Transfer (3 Stasiun)")
        st.caption(
            "Uji Transfer Model CIST-GNN Terlatih (Beijing -> Yogyakarta: BMKG Sleman, DTETI UGM, Amaranta Prambanan)"
        )

    tabs = st.tabs(
        [
            "Ringkasan & Benchmark",
            "Graf Stasiun (Fig. 1)",
            "Kurva Training (Fig. 5)",
            "Prediksi vs Aktual (Fig. 6)",
            "Interpretabilitas Fitur (Fig. 7)",
            "Galeri PNG & Ekspor",
        ]
    )

    # Load selected run artifacts
    metrics_data = load_json(selected_run / "test_metrics.json") if selected_run else None
    history_data = load_json(selected_run / "history.json") if selected_run else None
    attn_data = load_json(selected_run / "feature_attributions.json") if selected_run else None
    meta_data = load_json(selected_run / "run_metadata.json") if selected_run else None
    preds_path = (selected_run / "test_predictions.npz") if selected_run else None
    preds_npz = np.load(preds_path, allow_pickle=False) if (preds_path and preds_path.exists()) else None

    # ------------------------------------------------------------------
    # TAB 1: Ringkasan & Perbandingan
    # ------------------------------------------------------------------
    with tabs[0]:
        if not isinstance(metrics_data, dict):
            st.info("Pilih atau jalankan eksperimen terlebih dahulu untuk melihat metrik evaluasi.")
        else:
            overall = metrics_data["overall_unscaled"]
            r2_pct = overall["r2"] * 100.0
            mae = overall["mae"]
            rmse = overall["rmse"]

            if dataset_mode == "beijing":
                paper_full = CHAUHAN_2026_BENCHMARK["Full CIST-GNN (Paper)"]
                st.subheader("Hasil Uji Beijing (Test Set — Skala Asli µg/m³)")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric(
                    "R² Score (%)",
                    f"{r2_pct:.2f}%",
                    delta=f"{r2_pct - paper_full['r2_pct']:+.2f}% vs Paper (93.23%)",
                )
                c2.metric(
                    "MAE (µg/m³)",
                    f"{mae:.2f}",
                    delta=f"{mae - paper_full['mae']:+.2f} vs Paper (12.08)",
                    delta_color="inverse",
                )
                c3.metric(
                    "RMSE (µg/m³)",
                    f"{rmse:.2f}",
                    delta=f"{rmse - paper_full['rmse']:+.2f} vs Paper (21.66)",
                    delta_color="inverse",
                )
                best_ep = meta_data.get("best_epoch", "-") if isinstance(meta_data, dict) else "-"
                ep_ran = meta_data.get("epochs_ran", "-") if isinstance(meta_data, dict) else "-"
                c4.metric("Best Epoch", f"{best_ep} / {ep_ran}")

                if isinstance(meta_data, dict) and meta_data.get("source") == "synthetic":
                    st.warning(
                        "Run yang dipilih memakai **data sintetis (smoke test)**. "
                        "Pilih `beijing_baseline` atau latih pada dataset UCI Beijing asli."
                    )

                st.divider()
                col_l, col_r = st.columns([1.05, 1.0])
                with col_l:
                    st.subheader("Perbandingan dengan Table 4 & Table 6 Paper Chauhan (2026)")
                    comp_rows = [
                        {
                            "Model": f"▶ Run Ini ({selected_run.name})",
                            "R² (%)": round(r2_pct, 2),
                            "MAE (µg/m³)": round(mae, 2),
                            "RMSE (µg/m³)": round(rmse, 2),
                        }
                    ]
                    for model_name, vals in CHAUHAN_2026_BENCHMARK.items():
                        comp_rows.append(
                            {
                                "Model": model_name,
                                "R² (%)": vals["r2_pct"],
                                "MAE (µg/m³)": vals["mae"],
                                "RMSE (µg/m³)": vals["rmse"],
                            }
                        )
                    st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

            else:
                # Yogyakarta mode summary
                eval_mode = meta_data.get("eval_mode", "-") if isinstance(meta_data, dict) else "-"
                pers_overall = (metrics_data.get("persistence_baseline") or {}).get("overall_unscaled")

                st.subheader(f"Hasil Evaluasi Yogyakarta ({eval_mode} — Skala Asli µg/m³)")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric(
                    "R² Score (%)",
                    f"{r2_pct:.2f}%",
                    delta=(
                        f"{r2_pct - pers_overall['r2'] * 100.0:+.2f}% vs Persistence"
                        if pers_overall
                        else None
                    ),
                )
                c2.metric(
                    "MAE (µg/m³)",
                    f"{mae:.2f}",
                    delta=f"{mae - pers_overall['mae']:+.2f} vs Persistence" if pers_overall else None,
                    delta_color="inverse",
                )
                c3.metric(
                    "RMSE (µg/m³)",
                    f"{rmse:.2f}",
                    delta=f"{rmse - pers_overall['rmse']:+.2f} vs Persistence" if pers_overall else None,
                    delta_color="inverse",
                )
                n_windows = (
                    int(preds_npz["y_true"].shape[0])
                    if preds_npz is not None
                    else meta_data.get("eval_windows", "-")
                )
                c4.metric("Window Evaluasi", f"{n_windows} jam × 3 stasiun")

                if isinstance(meta_data, dict):
                    obs_f = ", ".join(meta_data.get("observed_features", []))
                    unobs_f = ", ".join(meta_data.get("unobserved_features", []))
                    st.info(
                        f"**Konteks Domain Shift Jogja:** Fitur terukur langsung = `{obs_f}` "
                        f"(angin km/h dikonversi ke m/s). Fitur sensor gas/PM10 tidak tersedia di IQAir Jogja = `{unobs_f}` "
                        "(diisi nilai netral rata-rata). "
                        f"Rentang waktu: `{meta_data.get('time_range_wib', '-')}`."
                    )

                st.divider()
                col_l, col_r = st.columns([1.15, 1.0])
                with col_l:
                    st.subheader("Perbandingan Eksperimen Yogyakarta vs Baseline")
                    comp_rows = []
                    for rdir in runs:
                        rm = load_json(rdir / "test_metrics.json")
                        rmeta = load_json(rdir / "run_metadata.json") or {}
                        if isinstance(rm, dict) and "overall_unscaled" in rm:
                            ov = rm["overall_unscaled"]
                            prefix = "▶ " if rdir == selected_run else ""
                            comp_rows.append(
                                {
                                    "Eksperimen": f"{prefix}{rdir.name}",
                                    "Mode": rmeta.get("eval_mode", "-"),
                                    "R² (%)": round(ov["r2"] * 100.0, 2),
                                    "MAE (µg/m³)": round(ov["mae"], 2),
                                    "RMSE (µg/m³)": round(ov["rmse"], 2),
                                }
                            )
                    if pers_overall:
                        comp_rows.append(
                            {
                                "Eksperimen": "Persistence Baseline (y_t+1 = y_t)",
                                "Mode": "naive_baseline",
                                "R² (%)": round(pers_overall["r2"] * 100.0, 2),
                                "MAE (µg/m³)": round(pers_overall["mae"], 2),
                                "RMSE (µg/m³)": round(pers_overall["rmse"], 2),
                            }
                        )
                    st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

            # Right column: Per-station metrics (shared for both 12 Beijing & 3 Jogja stations)
            with col_r:
                st.subheader(
                    "Performa per Stasiun Monitoring (3 Stasiun Jogja)"
                    if dataset_mode == "jogja"
                    else "Performa per Stasiun Monitoring (12 Stasiun)"
                )
                per_station = metrics_data.get("per_station_unscaled", {})
                st_rows = [
                    {
                        "Stasiun": name,
                        "R² (%)": round(vals["r2"] * 100.0, 2),
                        "MAE (µg/m³)": round(vals["mae"], 2),
                        "RMSE (µg/m³)": round(vals["rmse"], 2),
                    }
                    for name, vals in per_station.items()
                ]
                st_df = pd.DataFrame(st_rows)
                st.dataframe(st_df, width="stretch", hide_index=True)

            if not st_df.empty:
                fig_bar = go.Figure()
                fig_bar.add_trace(
                    go.Bar(
                        name="MAE (µg/m³)",
                        x=st_df["Stasiun"],
                        y=st_df["MAE (µg/m³)"],
                        marker_color="#16a085" if dataset_mode == "jogja" else "#2e86ab",
                    )
                )
                fig_bar.add_trace(
                    go.Bar(
                        name="RMSE (µg/m³)",
                        x=st_df["Stasiun"],
                        y=st_df["RMSE (µg/m³)"],
                        marker_color="#e67e22",
                    )
                )
                fig_bar.update_layout(
                    barmode="group",
                    title="MAE & RMSE per Stasiun",
                    yaxis_title="Error (µg/m³)",
                    height=360,
                    template="plotly_white",
                )
                st.plotly_chart(fig_bar, width="stretch")

    # ------------------------------------------------------------------
    # TAB 2: Graf Stasiun (Figure 1)
    # ------------------------------------------------------------------
    with tabs[1]:
        threshold = float(meta_data.get("distance_threshold_km", 30.0)) if isinstance(meta_data, dict) else 30.0
        fig_graph, graph_df = build_station_graph_plotly(
            dataset_mode=dataset_mode, threshold_km=threshold
        )
        st.plotly_chart(fig_graph, width="stretch")
        st.subheader("Detail Koordinat & Koneksi Tetangga (Haversine)")
        st.dataframe(graph_df, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # TAB 3: Kurva Training (Figure 5)
    # ------------------------------------------------------------------
    with tabs[2]:
        if not isinstance(history_data, list) or len(history_data) == 0:
            if isinstance(meta_data, dict) and meta_data.get("eval_mode") == "zeroshot_from_beijing":
                st.info(
                    "Run ini adalah **Zero-Shot Transfer** (langsung memakai bobot terlatih dari "
                    "`outputs/beijing_baseline/best_model.pt` tanpa retraining), sehingga tidak memiliki kurva training baru. "
                    "Pilih run **Fine-Tuned** (`jogja_finetuned_beijing`) atau mode **Beijing** untuk melihat kurva konvergensi epoch."
                )
            else:
                st.info("File `history.json` tidak ditemukan pada run terpilih.")
        else:
            hdf = pd.DataFrame(history_data)
            if "val_rmse" not in hdf.columns:
                hdf["val_rmse"] = np.sqrt(np.maximum(hdf["val_loss"], 0.0))
            has_mae = "val_mae" in hdf.columns
            ncols = 3 if has_mae else 2
            titles = ["Training & Validation MSE Loss", "Validation RMSE", "Validation MAE"][:ncols]
            fig_conv = make_subplots(rows=1, cols=ncols, subplot_titles=titles)

            fig_conv.add_trace(
                go.Scatter(x=hdf["epoch"], y=hdf["train_loss"], mode="lines", name="Train MSE", line=dict(color="#1f77b4")),
                row=1,
                col=1,
            )
            fig_conv.add_trace(
                go.Scatter(
                    x=hdf["epoch"],
                    y=hdf["val_loss"],
                    mode="lines",
                    name="Val MSE",
                    line=dict(color="#d62728", dash="dash"),
                ),
                row=1,
                col=1,
            )
            fig_conv.add_trace(
                go.Scatter(x=hdf["epoch"], y=hdf["val_rmse"], mode="lines", name="Val RMSE", line=dict(color="#e67e22")),
                row=1,
                col=2,
            )
            if has_mae:
                fig_conv.add_trace(
                    go.Scatter(x=hdf["epoch"], y=hdf["val_mae"], mode="lines", name="Val MAE", line=dict(color="#27ae60")),
                    row=1,
                    col=3,
                )

            best_ep = int(hdf.loc[hdf["val_loss"].idxmin(), "epoch"])
            for col_i in range(1, ncols + 1):
                fig_conv.add_vline(x=best_ep, line_dash="dot", line_color="gray", row=1, col=col_i)

            fig_conv.update_layout(
                height=420,
                template="plotly_white",
                title_text=f"Training Convergence Behavior (Best Epoch = {best_ep})",
            )
            st.plotly_chart(fig_conv, width="stretch")
            with st.expander("Lihat Tabel Log Epoch"):
                st.dataframe(hdf, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # TAB 4: Prediksi vs Aktual PM2.5 (Figure 6)
    # ------------------------------------------------------------------
    with tabs[3]:
        if preds_npz is None:
            st.info(
                "File `test_predictions.npz` belum tersedia untuk run ini. "
                "Jalankan ulang evaluasi/training di tab **Jalankan & Ekspor**."
            )
        else:
            y_true = preds_npz["y_true"]  # [M, N]
            y_pred = preds_npz["y_pred"]  # [M, N]
            station_names = [str(s) for s in preds_npz["station_names"].tolist()]
            has_ts = "timestamps_wib" in preds_npz.files
            ts_labels = [str(t) for t in preds_npz["timestamps_wib"].tolist()] if has_ts else None
            total_steps = int(y_true.shape[0])

            col_s1, col_s2, col_s3 = st.columns([1.4, 1.0, 1.0])
            with col_s1:
                st_idx = st.selectbox(
                    "Pilih Stasiun Monitoring",
                    options=list(range(len(station_names))),
                    format_func=lambda idx: f"Station {idx} — {station_names[idx]}",
                )
            with col_s2:
                min_win = min(12, total_steps)
                max_win = min(500, total_steps)
                if max_win > min_win:
                    window_len = st.slider(
                        "Jumlah Jam Ditampilkan",
                        min_value=min_win,
                        max_value=max_win,
                        value=min(200, max_win),
                    )
                else:
                    window_len = total_steps
                    st.metric("Jumlah Jam Tersedia", f"{total_steps} jam")
            with col_s3:
                max_start = max(0, total_steps - window_len)
                if max_start > 0:
                    start_step = st.slider(
                        "Mulai dari Jam ke-",
                        min_value=0,
                        max_value=max_start,
                        value=0,
                    )
                else:
                    start_step = 0
                    st.caption("Menampilkan seluruh rentang data uji.")

            end_step = min(total_steps, start_step + window_len)
            actual_slice = y_true[start_step:end_step, st_idx]
            pred_slice = y_pred[start_step:end_step, st_idx]
            slice_metrics = compute_regression_metrics(actual_slice, pred_slice)

            m1, m2, m3 = st.columns(3)
            m1.metric("MAE (Window Terpilih)", f"{slice_metrics['mae']:.2f} µg/m³")
            m2.metric("RMSE (Window Terpilih)", f"{slice_metrics['rmse']:.2f} µg/m³")
            m3.metric("R² (Window Terpilih)", f"{slice_metrics['r2'] * 100:.2f}%")

            x_axis = ts_labels[start_step:end_step] if ts_labels is not None else list(range(start_step, end_step))
            fig_ts = go.Figure()
            fig_ts.add_trace(
                go.Scatter(
                    x=x_axis,
                    y=actual_slice,
                    mode="lines+markers" if total_steps <= 60 else "lines",
                    name="Actual PM2.5",
                    line=dict(color="#2952a3", width=2.0),
                )
            )
            fig_ts.add_trace(
                go.Scatter(
                    x=x_axis,
                    y=pred_slice,
                    mode="lines+markers" if total_steps <= 60 else "lines",
                    name="Predicted PM2.5 (CIST-GNN)",
                    line=dict(color="#d63031", width=2.0, dash="dash"),
                )
            )
            fig_ts.update_layout(
                title=f"PM2.5 Prediction vs Actual — Station {st_idx} ({station_names[st_idx]})",
                xaxis_title="Waktu (WIB)" if has_ts else "Test Time Step (Jam)",
                yaxis_title="PM2.5 Concentration (µg/m³)",
                height=440,
                template="plotly_white",
                hovermode="x unified",
            )
            st.plotly_chart(fig_ts, width="stretch")

            if selected_run is not None:
                custom_png = selected_run / "figures" / f"fig6_station{st_idx}_{start_step}_{end_step}.png"
                if st.button("💾 Simpan & Siapkan Unduhan PNG (300 DPI) untuk Grafik Ini"):
                    plot_prediction_vs_actual(
                        y_true=y_true,
                        y_pred=y_pred,
                        station_names=station_names,
                        save_path=custom_png,
                        station_index=st_idx,
                        start_step=start_step,
                        num_steps=window_len,
                        dpi=300,
                    )
                    st.success(f"Grafik tersimpan di `{custom_png}`")
                if custom_png.exists():
                    st.download_button(
                        label="⬇️ Download PNG (300 DPI)",
                        data=custom_png.read_bytes(),
                        file_name=custom_png.name,
                        mime="image/png",
                    )

    # ------------------------------------------------------------------
    # TAB 5: Interpretabilitas Fitur (Figure 7)
    # ------------------------------------------------------------------
    with tabs[4]:
        if not isinstance(attn_data, dict) or "global_mean" not in attn_data:
            st.info("File `feature_attributions.json` tidak ditemukan pada run terpilih.")
        else:
            global_mean: dict[str, float] = attn_data["global_mean"]
            features = list(global_mean.keys())
            weights = [float(global_mean[f]) for f in features]

            st.caption(
                f"Total seluruh bobot Softmax Feature Attention = **{sum(weights):.4f}** "
                "(persis Eq. 7 & Figure 7 paper Chauhan et al., 2026)."
            )
            if dataset_mode == "jogja" and isinstance(meta_data, dict):
                st.caption(
                    f"Catatan Yogyakarta: hanya fitur `{', '.join(meta_data.get('observed_features', []))}` "
                    "yang terukur sensor lokal; 5 fitur polutan lainnya diisi nilai netral."
                )

            obs_set = set(meta_data.get("observed_features", features)) if isinstance(meta_data, dict) else set(features)
            bar_colors = [
                "#16a085" if (dataset_mode == "beijing" or f in obs_set) else "#95a5a6"
                for f in features
            ]
            fig_fi = go.Figure(
                go.Bar(
                    x=features,
                    y=weights,
                    text=[f"{w:.4f}" for w in weights],
                    textposition="outside",
                    marker_color=bar_colors,
                )
            )
            fig_fi.update_layout(
                title="Interpretable Feature Attention Weights (Global Average)",
                xaxis_title="Fitur Lingkungan & Polutan",
                yaxis_title="Average Attention Weight",
                yaxis_range=[0, max(weights) * 1.22 if weights else 0.2],
                height=420,
                template="plotly_white",
            )
            st.plotly_chart(fig_fi, width="stretch")

            col_h1, col_h2 = st.columns(2)
            with col_h1:
                per_station_attn = attn_data.get("per_station", {})
                if per_station_attn:
                    df_st_attn = pd.DataFrame.from_dict(per_station_attn, orient="index")
                    fig_hm1 = go.Figure(
                        go.Heatmap(
                            z=df_st_attn.values,
                            x=list(df_st_attn.columns),
                            y=list(df_st_attn.index),
                            colorscale="Teal",
                            colorbar=dict(title="Weight"),
                        )
                    )
                    fig_hm1.update_layout(
                        title="Attention per Stasiun × Fitur",
                        height=420,
                        template="plotly_white",
                    )
                    st.plotly_chart(fig_hm1, width="stretch")

            with col_h2:
                per_lag_attn = attn_data.get("per_lag", [])
                if per_lag_attn:
                    df_lag = pd.DataFrame(per_lag_attn)
                    lag_labels = [
                        f"t-{len(per_lag_attn) - 1 - i}" if i < len(per_lag_attn) - 1 else "t (terbaru)"
                        for i in range(len(per_lag_attn))
                    ]
                    fig_hm2 = go.Figure(
                        go.Heatmap(
                            z=df_lag.values,
                            x=list(df_lag.columns),
                            y=lag_labels,
                            colorscale="YlGnBu",
                            colorbar=dict(title="Weight"),
                        )
                    )
                    fig_hm2.update_layout(
                        title="Attention per Jam Historis (Lag t-11 .. t)",
                        height=420,
                        template="plotly_white",
                    )
                    st.plotly_chart(fig_hm2, width="stretch")

    # ------------------------------------------------------------------
    # TAB 6: Jalankan Eksperimen & Unduh Grafik Word (300 DPI PNG)
    # ------------------------------------------------------------------
    with tabs[5]:
        st.subheader("🖼️ Galeri Grafik PNG Siap Tempel ke Word / Tesis (300 DPI)")
        if selected_run is None:
            st.info("Belum ada hasil eksperimen untuk diekspor.")
        else:
            if st.button("🔄 Generate Ulang Grafik (300 DPI)", type="primary"):
                with st.spinner("Membuat grafik 300 DPI..."):
                    paths = generate_all_figures(selected_run, dpi=300)
                st.success(f"Berhasil membuat {len(paths)} grafik PNG di `{selected_run / 'figures'}`!")

            fig_dir = selected_run / "figures"
            fig_specs = [
                ("fig1_station_graph.png", "Figure 1 — Graf Stasiun Monitoring"),
                ("fig5_training_convergence.png", "Figure 5 — Kurva Konvergensi Training"),
                ("fig6_prediction_vs_actual.png", "Figure 6 — Prediksi vs Aktual PM2.5"),
                ("fig7_feature_importance.png", "Figure 7 — Feature Attention Importance"),
            ]

            cols = st.columns(2)
            for idx, (fname, caption) in enumerate(fig_specs):
                fpath = fig_dir / fname
                with cols[idx % 2]:
                    st.markdown(f"**{caption}**")
                    if fpath.exists():
                        st.image(str(fpath), width="stretch")
                        st.download_button(
                            label=f"Download {fname}",
                            data=fpath.read_bytes(),
                            file_name=f"{selected_run.name}_{fname}",
                            mime="image/png",
                            key=f"dl_{dataset_mode}_{fname}",
                        )
                    else:
                        st.caption("Tidak tersedia untuk run ini (misal Fig. 5 pada mode Zero-Shot).")

        st.divider()
        if READ_ONLY_MODE:
            st.info(
                "**Mode Demo Publik (`CIST_READ_ONLY=1`):** Training dinonaktifkan di server VPS "
                "agar RAM/CPU tetap stabil. Anda tetap dapat melihat hasil, grafik 300 DPI, dan Live Forecast."
            )
        elif dataset_mode == "beijing":
            st.subheader("🚀 Jalankan Download & Training Beijing Langsung dari Web")
            col_d1, col_d2 = st.columns([1.0, 2.0])
            with col_d1:
                st.markdown("**Langkah 1 — Dataset UCI Beijing**")
                if count_beijing_csvs(DATA_DIR) == 12:
                    st.success("12 file CSV UCI Beijing sudah siap.")
                if st.button("📥 Download Dataset UCI Beijing (~12 CSV)", width="stretch"):
                    with st.spinner("Mengunduh dan mengekstrak dataset UCI Beijing (2013-2017)..."):
                        try:
                            download_beijing_dataset(output_dir=DATA_DIR)
                            st.success("Berhasil! 12 file CSV siap dipakai training.")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Gagal mengunduh dataset: {exc}")

            with col_d2:
                st.markdown("**Langkah 2 — Jalankan Eksperimen Training Beijing**")
                with st.form("run_experiment_form_beijing"):
                    f1, f2, f3 = st.columns(3)
                    data_mode = f1.selectbox(
                        "Sumber Data",
                        options=["synthetic", "uci_beijing"],
                        format_func=lambda v: "Sintetis (Cepat)" if v == "synthetic" else "UCI Beijing Asli (420k baris)",
                    )
                    variant = f2.selectbox(
                        "Varian Model (Table 5 & 6)",
                        options=["full", "without_gat", "without_gru", "without_feature_attention"],
                    )
                    humidity = f3.selectbox("Fitur #8", options=["RH", "DEWP", "PRES"])

                    f4, f5, f6 = st.columns(3)
                    max_epochs = f4.number_input("Max Epochs", min_value=1, max_value=150, value=10)
                    patience = f5.number_input("Early Stopping Patience", min_value=1, max_value=50, value=20)
                    run_name = f6.text_input("Nama Folder Output", value="web_run_demo")

                    submitted = st.form_submit_button("▶️ Mulai Training Beijing", type="primary")

                if submitted:
                    out_dir = OUTPUTS_ROOT / run_name.strip()
                    cmd = [
                        sys.executable,
                        str(PROJECT_ROOT / "scripts" / "train_baseline.py"),
                        "--config",
                        str(PROJECT_ROOT / "configs" / "beijing_baseline.yaml"),
                        "--variant",
                        variant,
                        "--humidity-feature",
                        humidity,
                        "--max-epochs",
                        str(int(max_epochs)),
                        "--patience",
                        str(int(patience)),
                        "--output-dir",
                        str(out_dir),
                    ]
                    if data_mode == "synthetic":
                        cmd.append("--synthetic")
                    elif count_beijing_csvs(DATA_DIR) < 12:
                        st.error("Dataset UCI Beijing belum lengkap. Klik tombol Download di sebelah kiri dulu.")
                        st.stop()

                    with st.spinner(f"Menjalankan training ({run_name})... mohon tunggu sampai selesai."):
                        proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True)

                    if proc.returncode == 0:
                        st.success(f"Training selesai! Hasil & grafik PNG tersimpan di `{out_dir}`.")
                        with st.expander("Lihat Log Terminal", expanded=True):
                            st.code(proc.stdout, language="text")
                        st.info("Klik **Refresh Daftar Hasil** di sidebar kiri untuk melihat hasil barunya.")
                    else:
                        st.error(f"Training gagal (exit code {proc.returncode}).")
                        st.code(proc.stderr or proc.stdout, language="text")
        else:
            st.subheader("🚀 Uji / Fine-Tune Model Beijing pada Dataset Yogyakarta (`data/scrapped`)")
            beijing_ckpt = OUTPUTS_ROOT / "beijing_baseline" / "best_model.pt"
            if not beijing_ckpt.exists():
                st.error("Checkpoint `outputs/beijing_baseline/best_model.pt` belum ditemukan. Latih model Beijing dulu.")
            else:
                with st.form("run_experiment_form_jogja"):
                    j1, j2, j3 = st.columns(3)
                    jogja_mode = j1.selectbox(
                        "Mode Transfer",
                        options=["zeroshot", "finetune"],
                        format_func=lambda m: (
                            "Zero-Shot (Langsung Pakai Model Beijing)"
                            if m == "zeroshot"
                            else "Fine-Tune (Adaptasi Model Beijing ke Jogja)"
                        ),
                    )
                    jogja_epochs = j2.number_input("Max Epochs (Fine-Tune)", min_value=5, max_value=200, value=100)
                    jogja_run_name = j3.text_input("Nama Folder Output", value="jogja_web_run")
                    jogja_submit = st.form_submit_button("▶️ Jalankan Evaluasi Jogja", type="primary")

                if jogja_submit:
                    out_dir = OUTPUTS_ROOT / jogja_run_name.strip()
                    cmd = [
                        sys.executable,
                        str(PROJECT_ROOT / "scripts" / "evaluate_jogja.py"),
                        "--mode",
                        jogja_mode,
                        "--scrapped-dir",
                        str(SCRAPPED_DIR),
                        "--checkpoint",
                        str(beijing_ckpt),
                        "--max-epochs",
                        str(int(jogja_epochs)),
                        "--output-dir",
                        str(out_dir),
                    ]
                    with st.spinner(f"Menjalankan evaluasi Yogyakarta ({jogja_mode})..."):
                        proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True)

                    if proc.returncode == 0:
                        st.success(f"Selesai! Hasil tersimpan di `{out_dir}`.")
                        with st.expander("Lihat Log Terminal", expanded=True):
                            st.code(proc.stdout, language="text")
                        st.info("Klik **Refresh Daftar Hasil** di sidebar kiri untuk melihat hasil barunya.")
                    else:
                        st.error(f"Gagal (exit code {proc.returncode}).")
                        st.code(proc.stderr or proc.stdout, language="text")


if __name__ == "__main__":
    main()
