"""Streamlit Mode 4 UI renderer: Operational Live Monitoring & Forecasting for Yogyakarta."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _render_status_badge(label: str, color: str) -> str:
    return (
        f"<span style='background:{color}; color:#111; padding:3px 10px; "
        f"border-radius:999px; font-weight:600; font-size:0.82rem;'>{label}</span>"
    )


def render_jogja_live_mode(
    outputs_root: Path,
    project_root: Path,
    jogja_data_dir: Path,
    read_only: bool = False,
) -> None:
    """Render real-time Yogyakarta PM2.5 monitoring & multi-horizon thesis forecast."""
    live_dir = outputs_root / "live_jogja"
    forecast_path = live_dir / "latest_forecast.json"
    data = _load_json(forecast_path)

    st.title("🟢 Live Monitoring & Forecast PM2.5 — Yogyakarta")
    st.caption(
        "Prediksi Operasional Multi-Horizon berbasis Model Skripsi **B5_CIST_Gauss_Gated** "
        "(Distance-Modulated Gaussian GAT + Calendar-Conditioned Gated Future Weather Fusion)"
    )

    top_c1, top_c2 = st.columns([4, 1])
    with top_c2:
        if st.button("🔄 Refresh Live Data", width="stretch", key="refresh_live_btn"):
            st.rerun()

    if data is None:
        st.warning(
            f"Belum ada file prediksi live di `{forecast_path}`. "
            "Jalankan `scripts/predict_jogja_live.py` (otomatis via cron tiap jam di VPS)."
        )
        if not read_only:
            if st.button("▶️ Generate Live Forecast Sekarang", type="primary"):
                cmd = [
                    sys.executable,
                    str(project_root / "scripts" / "predict_jogja_live.py"),
                    "--data-dir",
                    str(jogja_data_dir),
                    "--checkpoint-dir",
                    str(outputs_root / "jogja_fusion_open_meteo" / "checkpoints"),
                    "--output-dir",
                    str(live_dir),
                ]
                with st.spinner("Menjalankan inferensi live..."):
                    proc = subprocess.run(cmd, cwd=str(project_root), capture_output=True, text=True)
                if proc.returncode == 0:
                    st.success("Live forecast berhasil diperbarui!")
                    st.rerun()
                else:
                    st.error("Gagal menjalankan inferensi live.")
                    st.code(proc.stderr or proc.stdout, language="text")
        return

    with top_c1:
        st.info(
            f"🕒 **Update Terakhir:** `{data.get('generated_at_wib', '-')}` | "
            f"**Origin Observasi:** `{data.get('origin_wib', '-')}` | "
            f"**Model:** `{data.get('model_key', '-')}` | "
            f"**Cuaca:** `{data.get('weather_provider', 'open_meteo')}`"
        )

    station_names: list[str] = data.get("station_names", [])
    current_obs: dict[str, dict] = data.get("current_observations", {})
    forecasts: dict[str, dict] = data.get("forecasts", {})
    horizons_sorted = sorted(int(k) for k in forecasts.keys())

    # ------------------------------------------------------------------
    # 1. Live Station Cards (Current PM2.5 + Weather + Next-Horizon Preview)
    # ------------------------------------------------------------------
    st.subheader("📍 Kondisi Terkini & Ringkasan Prediksi per Stasiun")
    card_cols = st.columns(max(len(station_names), 1))
    first_h = str(horizons_sorted[0]) if horizons_sorted else None
    last_h = str(horizons_sorted[-1]) if horizons_sorted else None

    for idx, sname in enumerate(station_names):
        obs = current_obs.get(sname, {})
        pm_now = float(obs.get("pm25", 0.0))
        cat_label = str(obs.get("category", "-"))
        cat_color = str(obs.get("category_color", "#95a5a6"))

        with card_cols[idx]:
            with st.container(border=True):
                st.markdown(f"### {sname}")
                st.markdown(_render_status_badge(cat_label, cat_color), unsafe_allow_html=True)

                delta_txt = None
                if first_h and sname in forecasts[first_h].get("predictions", {}):
                    p1 = forecasts[first_h]["predictions"][sname]
                    delta_txt = f"+{first_h}j → {p1['pm25_pred']:.1f} µg/m³ ({p1['delta_vs_now']:+.1f})"

                st.metric(
                    label="PM2.5 Terkini",
                    value=f"{pm_now:.1f} µg/m³",
                    delta=delta_txt,
                    delta_color="inverse",
                )
                st.caption(
                    f"🌡️ {obs.get('temp_c', '-')}°C · 💧 RH {obs.get('rh_pct', '-')}% · "
                    f"💨 {obs.get('wspm_ms', '-')} m/s · 🧭 {obs.get('pres_hpa', '-')} hPa"
                )
                if last_h and last_h != first_h and sname in forecasts[last_h].get("predictions", {}):
                    pl = forecasts[last_h]["predictions"][sname]
                    st.caption(
                        f"🔮 Horizon +{last_h} jam ({forecasts[last_h]['target_wib'][-10:]}): "
                        f"**{pl['pm25_pred']:.1f} ± {pl['pm25_std']:.1f} µg/m³** ({pl['category']})"
                    )

    st.divider()

    # ------------------------------------------------------------------
    # 2. Interactive 24h Observed History + Multi-Horizon Forecast Chart
    # ------------------------------------------------------------------
    st.subheader("📈 Kurva Histori 24 Jam & Prediksi Multi-Horizon (WIB)")
    selected_station = st.selectbox(
        "Pilih Stasiun Monitoring",
        options=station_names,
        index=0,
        key="live_station_select",
    )

    recent = data.get("recent_history", {})
    rec_ts = recent.get("timestamps_wib", [])
    rec_vals = recent.get("pm25", {}).get(selected_station, [])

    fut_ts: list[str] = []
    fut_pred: list[float] = []
    fut_upper: list[float] = []
    fut_lower: list[float] = []
    fut_labels: list[str] = []

    # Anchor forecast curve at the origin point for smooth visual continuity
    origin_wib = data.get("origin_wib", "")
    origin_pm = float(current_obs.get(selected_station, {}).get("pm25", 0.0))
    if origin_wib:
        fut_ts.append(origin_wib)
        fut_pred.append(origin_pm)
        fut_upper.append(origin_pm)
        fut_lower.append(origin_pm)
        fut_labels.append("Origin (Aktual)")

    for h in horizons_sorted:
        f_h = forecasts[str(h)]
        pred_entry = f_h.get("predictions", {}).get(selected_station)
        if not pred_entry:
            continue
        p_mean = float(pred_entry["pm25_pred"])
        p_std = float(pred_entry["pm25_std"])
        fut_ts.append(f_h["target_wib"])
        fut_pred.append(p_mean)
        fut_upper.append(p_mean + p_std)
        fut_lower.append(max(0.0, p_mean - p_std))
        fut_labels.append(f"+{h}h ({pred_entry['category']})")

    fig = go.Figure()
    if rec_ts and rec_vals:
        fig.add_trace(
            go.Scatter(
                x=rec_ts,
                y=rec_vals,
                mode="lines+markers",
                name="Observasi Aktual (24 Jam Terakhir)",
                line=dict(color="#1f77b4", width=2.5),
                marker=dict(size=5),
            )
        )

    if len(fut_ts) > 1:
        # Uncertainty band (+/- 1 std across ensemble seeds)
        fig.add_trace(
            go.Scatter(
                x=fut_ts + fut_ts[::-1],
                y=fut_upper + fut_lower[::-1],
                fill="toself",
                fillcolor="rgba(231, 76, 60, 0.16)",
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip",
                name="Rentang Ketidakpastian (±1 SD Ensemble)",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=fut_ts,
                y=fut_pred,
                mode="lines+markers+text",
                name=f"Prediksi {data.get('model_key', 'CIST-GNN')}",
                line=dict(color="#e74c3c", width=3, dash="dash"),
                marker=dict(size=9, symbol="diamond"),
                text=[f"{v:.1f}" if i > 0 else "" for i, v in enumerate(fut_pred)],
                textposition="top center",
                hovertext=fut_labels,
            )
        )

    # EPA / BMKG threshold reference lines
    fig.add_hline(y=12.0, line_dash="dot", line_color="#2ecc71", annotation_text="Batas Baik (12 µg/m³)")
    fig.add_hline(y=35.4, line_dash="dot", line_color="#f39c12", annotation_text="Batas Sedang (35.4 µg/m³)")
    if origin_wib:
        fig.add_vline(x=origin_wib, line_dash="dash", line_color="#7f8c8d")

    fig.update_layout(
        title=f"Histori & Prediksi PM2.5 Live — {selected_station}",
        xaxis_title="Waktu (WIB)",
        yaxis_title="Konsentrasi PM2.5 (µg/m³)",
        height=460,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=30, t=70, b=40),
    )
    st.plotly_chart(fig, width="stretch")

    # ------------------------------------------------------------------
    # 3. Multi-Horizon Forecast + Operational Weather Table
    # ------------------------------------------------------------------
    st.subheader(f"📋 Tabel Prediksi & Prakiraan Cuaca Operasional — {selected_station}")
    table_rows = []
    for h in horizons_sorted:
        f_h = forecasts[str(h)]
        p = f_h.get("predictions", {}).get(selected_station)
        if not p:
            continue
        wx = p.get("weather_forecast", {})
        table_rows.append(
            {
                "Horizon": f"+{h} jam",
                "Waktu Target (WIB)": f_h.get("target_wib", "-"),
                "Prediksi PM2.5 (µg/m³)": f"{p['pm25_pred']:.2f} ± {p['pm25_std']:.2f}",
                "Delta vs Sekarang": f"{p['delta_vs_now']:+.2f}",
                "Kategori": p.get("category", "-"),
                "Suhu (°C)": wx.get("temp_c", "-"),
                "RH (%)": wx.get("rh_pct", "-"),
                "Hujan (mm / %)": f"{wx.get('precip_mm', 0)} mm ({wx.get('precip_prob_pct', 0):.0f}%)",
                "Angin (m/s)": wx.get("wspm_ms", "-"),
                "Awan (%)": wx.get("cloud_pct", "-"),
            }
        )
    if table_rows:
        st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

    st.divider()

    # ------------------------------------------------------------------
    # 4. Live Interpretability S4 (Gate g, Spatial GAT 3x3, Feature Attention)
    # ------------------------------------------------------------------
    st.subheader("🔍 Interpretabilitas Live S4 (Mengapa Model Memprediksi Angka Ini?)")
    if horizons_sorted:
        interp_h = st.select_slider(
            "Pilih Horizon untuk Inspeksi Interpretabilitas Live",
            options=horizons_sorted,
            value=horizons_sorted[-1],
            format_func=lambda h: f"+{h} jam",
            key="live_interp_h",
        )
        interp = forecasts[str(interp_h)].get("interpretability", {})

        ic1, ic2 = st.columns(2)
        with ic1:
            # Fusion Gate g across horizons
            gate_h_x = []
            gate_h_y = []
            for h in horizons_sorted:
                gm = forecasts[str(h)].get("interpretability", {}).get("fusion_gate_mean")
                if gm is not None:
                    gate_h_x.append(f"+{h}h")
                    gate_h_y.append(float(gm))
            if gate_h_x:
                fig_g = go.Figure(
                    go.Bar(
                        x=gate_h_x,
                        y=gate_h_y,
                        text=[f"{v:.3f}" for v in gate_h_y],
                        textposition="auto",
                        marker_color="#16a085",
                    )
                )
                fig_g.update_layout(
                    title="Live Fusion Gate g (Bobot Prakiraan Cuaca vs Histori)",
                    xaxis_title="Horizon",
                    yaxis_title="Mean Gate g ∈ [0, 1]",
                    yaxis=dict(range=[0, 1]),
                    height=340,
                    template="plotly_white",
                )
                st.plotly_chart(fig_g, width="stretch")
                st.caption(
                    "Semakin tinggi nilai **g → 1**, semakin besar ketergantungan model terhadap "
                    "prakiraan cuaca masa depan dibanding persistensi historis."
                )

        with ic2:
            sa = interp.get("spatial_attention_3x3")
            if sa is not None:
                sa_arr = np.asarray(sa, dtype=float)
                fig_sa = go.Figure(
                    go.Heatmap(
                        z=sa_arr,
                        x=station_names,
                        y=station_names,
                        colorscale="YlGnBu",
                        zmin=0.0,
                        zmax=1.0,
                        text=np.round(sa_arr, 3),
                        texttemplate="%{text}",
                    )
                )
                fig_sa.update_layout(
                    title=f"Live Gaussian GAT Spatial Attention 3×3 (Horizon +{interp_h}h)",
                    xaxis_title="Stasiun Sumber (Tetangga j)",
                    yaxis_title="Stasiun Target (i)",
                    height=340,
                    template="plotly_white",
                )
                st.plotly_chart(fig_sa, width="stretch")

        fa = interp.get("feature_attention")
        if isinstance(fa, dict) and fa:
            fa_items = sorted(fa.items(), key=lambda kv: kv[1], reverse=True)
            fig_fa = go.Figure(
                go.Bar(
                    x=[k for k, _ in fa_items],
                    y=[v for _, v in fa_items],
                    text=[f"{v:.3f}" for _, v in fa_items],
                    textposition="auto",
                    marker_color="#2980b9",
                )
            )
            fig_fa.update_layout(
                title=f"Live Feature Attention Softmax (Horizon +{interp_h}h)",
                xaxis_title="Fitur Historis",
                yaxis_title="Bobot α (Σ = 1)",
                height=300,
                template="plotly_white",
            )
            st.plotly_chart(fig_fa, width="stretch")

    # ------------------------------------------------------------------
    # 5. Automatic Live Verification Log (Past Forecasts vs Arrived Actuals)
    # ------------------------------------------------------------------
    verified = data.get("verified_history", [])
    st.divider()
    st.subheader("✅ Verifikasi Otomatis Prediksi Live vs Aktual")
    if verified:
        v_rows = []
        for item in reversed(verified[-30:]):
            row = {
                "Origin (WIB)": item["origin_wib"],
                "Horizon": f"+{item['horizon']}h",
                "Target (WIB)": item["target_wib"],
                "MAE 3 Stasiun (µg/m³)": item["mae"],
            }
            for sname, sv in item.get("stations", {}).items():
                row[f"{sname} (Pred / Akt)"] = f"{sv['pred']:.1f} / {sv['actual']:.1f}"
            v_rows.append(row)
        st.dataframe(pd.DataFrame(v_rows), width="stretch", hide_index=True)
    else:
        st.info(
            "Log verifikasi live akan terisi otomatis begitu jam target prediksi telah terlewati "
            "dan data aktual baru masuk dari `iqair-collector`."
        )
