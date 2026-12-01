"""Streamlit Mode 3 UI renderer: Yogyakarta Future Weather Fusion (Skripsi BAB 3 Suite)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from cist_gnn.training.metrics import compute_regression_metrics
from cist_gnn.visualization.fusion_plots import generate_fusion_figures


def _load_json(path: Path) -> dict | list | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def render_jogja_fusion_mode(
    selected_run: Path | None,
    project_root: Path,
    outputs_root: Path,
    scrapped_dir: Path,
    station_graph_builder,
    read_only: bool = False,
) -> None:
    """Render the complete 6-tab BAB 3 Future Weather Fusion dashboard."""
    st.title("🚀 CIST-GNN Future Weather Fusion — Yogyakarta (Skripsi BAB 3)")
    st.caption(
        "Uji Hipotesis H1 (Future Weather Concat vs Gated Fusion) & H2 (Binary K3 vs Distance-Modulated Gaussian GAT vs GRU Lokal/Multistasiun) — As-Of Join Anti-Leakage"
    )

    tabs = st.tabs(
        [
            "📊 Ringkasan H1 & H2 + Uji DM/FDR",
            "📈 Perbandingan Lintas Horizon",
            "🎯 Prediksi vs Aktual (Multi-Model)",
            "🔍 Interpretabilitas S4 (Gate g & GAT)",
            "🗺️ Graf K3 & Prior Gaussian",
            "🚀 Jalankan Eksperimen BAB 3 & PNG",
        ]
    )

    results = _load_json(selected_run / "fusion_results.json") if selected_run else None
    dm_rows = _load_json(selected_run / "dm_fdr_tests.json") if selected_run else None
    s4_data = _load_json(selected_run / "s4_interpretability.json") if selected_run else None

    available_horizons: list[int] = (
        sorted(int(h) for h in results.get("horizons", {}).keys())
        if isinstance(results, dict)
        else []
    )

    # ------------------------------------------------------------------
    # TAB 1: Ringkasan H1 & H2 + Diebold-Mariano FDR
    # ------------------------------------------------------------------
    with tabs[0]:
        if not isinstance(results, dict) or not available_horizons:
            st.info(
                "Belum ada hasil eksperimen BAB 3 terpilih. Jalankan suite di tab **Jalankan Eksperimen BAB 3 & PNG**."
            )
        else:
            provider = results.get("weather_provider", "open_meteo")
            is_op = bool(results.get("is_operational", True))
            if not is_op:
                st.warning(
                    "⚠️ **Skenario S3 — ORACLE (NON-OPERASIONAL):** Run ini memakai cuaca observasi aktual masa depan "
                    "sebagai batas atas teoritis penalti galat prakiraan (bukan kinerja operasional)."
                )

            sel_h = st.selectbox(
                "Pilih Horizon Evaluasi (h)",
                options=available_horizons,
                format_func=lambda h: f"h = +{h} jam ke depan",
                key="fusion_tab1_h",
            )
            h_block = results["horizons"][str(sel_h)]
            audit = h_block.get("audit", {})
            models_dict: dict[str, dict] = h_block["models"]

            if audit.get("pilot_short_dataset_notice"):
                st.info(
                    f"**Status Data Pilot:** Total sampel valid h=+{sel_h} jam = **{audit.get('total_valid_samples')}** "
                    f"(Train={audit.get('train_samples')}, Val={audit.get('val_samples')}, Test={audit.get('test_samples')}, "
                    f"gap={audit.get('gap_hours_used')} jam, target uji **0% imputasi**). "
                    "Pipeline otomatis membuka seluruh horizon hingga 24 jam penuh saat data scraping bertambah ke 1–3 bulan."
                )

            # Top KPIs
            ranked = sorted(models_dict.items(), key=lambda kv: kv[1]["overall"]["mae_mean"])
            best_k, best_v = ranked[0]
            a6 = models_dict.get("A6_CIST_K3_Hist", {}).get("overall")
            a8 = models_dict.get("A8_CIST_K3_Gated", {}).get("overall")
            b5 = models_dict.get("B5_CIST_Gauss_Gated", {}).get("overall")

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Model Terbaik (MAE)", best_k, delta=f"MAE {best_v['overall']['mae_mean']:.2f} µg/m³")
            k2.metric("RMSE Terbaik", f"{best_v['overall']['rmse_mean']:.2f} µg/m³", delta=f"R² {best_v['overall']['r2_mean']*100:.1f}%")
            if a6 and a8:
                diff_h1 = a8["mae_mean"] - a6["mae_mean"]
                k3.metric(
                    "H1: Gated vs Hist (K3)",
                    f"{a8['mae_mean']:.2f} µg/m³",
                    delta=f"{diff_h1:+.2f} vs A6 Hist",
                    delta_color="inverse",
                )
            if a8 and b5:
                diff_h2 = b5["mae_mean"] - a8["mae_mean"]
                k4.metric(
                    "H2: Gauss GAT vs K3",
                    f"{b5['mae_mean']:.2f} µg/m³",
                    delta=f"{diff_h2:+.2f} vs A8 K3",
                    delta_color="inverse",
                )

            st.subheader(f"Leaderboard Lengkap Model BAB 3 (h = +{sel_h} jam, Provider: `{provider}`)")
            lb_rows = []
            for mkey, mval in ranked:
                ov = mval["overall"]
                lb_rows.append(
                    {
                        "Kode Model": mkey,
                        "Deskripsi (Tabel 3.5–3.6)": mval.get("label", mkey),
                        "Parameter": mval.get("param_count", 0),
                        "MAE (µg/m³)": f"{ov['mae_mean']:.3f} ± {ov['mae_std']:.2f}",
                        "RMSE (µg/m³)": f"{ov['rmse_mean']:.3f} ± {ov['rmse_std']:.2f}",
                        "R² (%)": f"{ov['r2_mean']*100:.2f}% ± {ov['r2_std']*100:.1f}%",
                    }
                )
            st.dataframe(pd.DataFrame(lb_rows), width="stretch", hide_index=True)

            # Per-station breakdown for selected model
            col_st1, col_st2 = st.columns([1.0, 1.35])
            with col_st1:
                st.subheader("Performa per Stasiun")
                inspect_m = st.selectbox(
                    "Pilih Model untuk Rincian Stasiun",
                    options=[k for k, _ in ranked],
                    key="fusion_tab1_station_model",
                )
                st_rows = [
                    {
                        "Stasiun": sname,
                        "MAE (µg/m³)": round(sv["mae_mean"], 3),
                        "RMSE (µg/m³)": round(sv["rmse_mean"], 3),
                        "R² (%)": round(sv["r2_mean"] * 100.0, 2),
                    }
                    for sname, sv in models_dict[inspect_m]["per_station"].items()
                ]
                st.dataframe(pd.DataFrame(st_rows), width="stretch", hide_index=True)

            with col_st2:
                st.subheader(f"Uji Signifikansi Diebold–Mariano + BH-FDR (h = +{sel_h} jam)")
                if isinstance(dm_rows, list) and dm_rows:
                    dm_h = [r for r in dm_rows if int(r["horizon"]) == int(sel_h)]
                    if dm_h:
                        dm_df = pd.DataFrame(
                            [
                                {
                                    "Hipotesis": r["hypothesis"],
                                    "Perbandingan (M1 vs M2)": r["comparison"],
                                    "ΔMAE (M1−M2)": round(r["mae_diff_m1_minus_m2"], 3),
                                    "DM Stat": round(r["dm_stat_mae"], 3),
                                    "p-val": round(r["p_value_mae"], 4),
                                    "q-FDR": round(r["q_fdr_mae"], 4),
                                    "Sig (α=0.05)": "✅ Ya" if r["significant_fdr_mae"] else "Tidak",
                                }
                                for r in dm_h
                            ]
                        )
                        st.dataframe(dm_df, width="stretch", hide_index=True)
                        st.caption("ΔMAE negatif (< 0) berarti Model 1 memiliki galat lebih rendah daripada Model 2.")
                else:
                    st.info("Tabel uji Diebold–Mariano tidak ditemukan.")

    # ------------------------------------------------------------------
    # TAB 2: Perbandingan Lintas Horizon
    # ------------------------------------------------------------------
    with tabs[1]:
        if not isinstance(results, dict) or not available_horizons:
            st.info("Pilih atau jalankan eksperimen BAB 3 terlebih dahulu.")
        else:
            metric_choice = st.radio(
                "Pilih Metrik Grafik",
                options=["mae_mean", "rmse_mean"],
                format_func=lambda m: "MAE (µg/m³)" if m == "mae_mean" else "RMSE (µg/m³)",
                horizontal=True,
            )
            all_model_keys = list(results["horizons"][str(available_horizons[0])]["models"].keys())
            default_keys = [
                k
                for k in (
                    "A1_Persistence",
                    "A2_GRU_Local_Hist",
                    "A5_GRU_Multi_Future",
                    "A6_CIST_K3_Hist",
                    "A7_CIST_K3_Concat",
                    "A8_CIST_K3_Gated",
                    "B5_CIST_Gauss_Gated",
                )
                if k in all_model_keys
            ]
            chosen_keys = st.multiselect("Pilih Model Ditampilkan", options=all_model_keys, default=default_keys)

            fig_h = go.Figure()
            for mkey in chosen_keys:
                ys = []
                stds = []
                for h in available_horizons:
                    ov = results["horizons"][str(h)]["models"][mkey]["overall"]
                    ys.append(ov[metric_choice])
                    stds.append(ov[metric_choice.replace("_mean", "_std")])
                fig_h.add_trace(
                    go.Scatter(
                        x=[f"+{h} jam" for h in available_horizons],
                        y=ys,
                        error_y=dict(type="data", array=stds, visible=True),
                        mode="lines+markers",
                        name=mkey,
                        line=dict(width=2.2),
                    )
                )
            ylabel = "MAE (µg/m³)" if metric_choice == "mae_mean" else "RMSE (µg/m³)"
            fig_h.update_layout(
                title=f"Perbandingan {ylabel} Lintas Horizon (Rata-rata ± Std Multi-Seed)",
                xaxis_title="Horizon Prediksi",
                yaxis_title=ylabel,
                height=460,
                template="plotly_white",
            )
            st.plotly_chart(fig_h, width="stretch")

    # ------------------------------------------------------------------
    # TAB 3: Prediksi vs Aktual (Multi-Model Overlay)
    # ------------------------------------------------------------------
    with tabs[2]:
        if selected_run is None or not available_horizons:
            st.info("Pilih atau jalankan eksperimen BAB 3 terlebih dahulu.")
        else:
            c_p1, c_p2 = st.columns([1.0, 1.4])
            with c_p1:
                pred_h = st.selectbox(
                    "Horizon Prediksi",
                    options=available_horizons,
                    format_func=lambda h: f"h = +{h} jam",
                    key="fusion_tab3_h",
                )
            npz_path = selected_run / f"predictions_h{pred_h}.npz"
            if not npz_path.exists():
                st.warning(f"File `{npz_path.name}` tidak ditemukan.")
            else:
                npz = np.load(npz_path, allow_pickle=False)
                y_true = npz["y_true"]
                station_names = [str(s) for s in npz["station_names"].tolist()]
                ts_wib = [str(t) for t in npz["timestamps_wib"].tolist()]
                pred_keys = [k.replace("pred__", "") for k in npz.files if k.startswith("pred__")]

                with c_p2:
                    st_idx = st.selectbox(
                        "Stasiun Yogyakarta",
                        options=list(range(len(station_names))),
                        format_func=lambda idx: f"Station {idx} — {station_names[idx]}",
                        key="fusion_tab3_st",
                    )

                default_overlay = [
                    k
                    for k in ("A6_CIST_K3_Hist", "A8_CIST_K3_Gated", "B5_CIST_Gauss_Gated", "A1_Persistence")
                    if k in pred_keys
                ]
                overlay_models = st.multiselect(
                    "Pilih Model untuk Dibandingkan di Grafik",
                    options=pred_keys,
                    default=default_overlay,
                )

                fig_p = go.Figure()
                fig_p.add_trace(
                    go.Scatter(
                        x=ts_wib,
                        y=y_true[:, st_idx],
                        mode="lines+markers",
                        name="Actual PM2.5 (Observasi Asli)",
                        line=dict(color="#1f2937", width=2.8),
                    )
                )
                palette = ["#d63031", "#16a085", "#2980b9", "#e67e22", "#8e44ad", "#7f8c8d"]
                metric_rows = []
                for idx_m, mkey in enumerate(overlay_models):
                    yp = npz[f"pred__{mkey}"][:, st_idx]
                    m_st = compute_regression_metrics(y_true[:, st_idx], yp)
                    metric_rows.append(
                        {
                            "Model": mkey,
                            "MAE (µg/m³)": round(m_st["mae"], 3),
                            "RMSE (µg/m³)": round(m_st["rmse"], 3),
                            "R² (%)": round(m_st["r2"] * 100.0, 2),
                        }
                    )
                    fig_p.add_trace(
                        go.Scatter(
                            x=ts_wib,
                            y=yp,
                            mode="lines+markers",
                            name=mkey,
                            line=dict(color=palette[idx_m % len(palette)], width=2.0, dash="dash"),
                        )
                    )
                fig_p.update_layout(
                    title=f"Prediksi vs Aktual PM2.5 — {station_names[st_idx]} (h = +{pred_h} jam, Target Uji Asli Tanpa Imputasi)",
                    xaxis_title="Waktu Target (WIB)",
                    yaxis_title="PM2.5 (µg/m³)",
                    height=450,
                    template="plotly_white",
                    hovermode="x unified",
                )
                st.plotly_chart(fig_p, width="stretch")
                if metric_rows:
                    st.dataframe(pd.DataFrame(metric_rows), width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # TAB 4: Interpretabilitas S4 (Feature Attention, GAT 3x3, Gate g)
    # ------------------------------------------------------------------
    with tabs[3]:
        if not isinstance(s4_data, dict) or not s4_data.get("by_horizon"):
            st.info("Data interpretabilitas S4 (`s4_interpretability.json`) belum tersedia.")
        else:
            st.subheader("1. Gerbang Fusi Adaptif g (Eq. 2.11): Bobot Future Weather vs Histori")
            st.caption("Nilai `g` mendekati `1.0` = model lebih mengandalkan **Prakiraan Cuaca Masa Depan**; mendekati `0.0` = lebih mengandalkan **Histori PM2.5**.")

            s4_horizons = sorted(int(h) for h in s4_data["by_horizon"].keys())
            fig_g = go.Figure()
            for mkey, color in (
                ("A8_CIST_K3_Gated", "#d63031"),
                ("B5_CIST_Gauss_Gated", "#16a085"),
                ("A5_GRU_Multi_Future", "#8e44ad"),
                ("B3_NoGAT_Future", "#e67e22"),
            ):
                xs, ys = [], []
                for h in s4_horizons:
                    val = s4_data["by_horizon"][str(h)].get(mkey, {}).get("fusion_gate_mean")
                    if val is not None:
                        xs.append(f"+{h} jam")
                        ys.append(float(val))
                if xs:
                    fig_g.add_trace(
                        go.Scatter(x=xs, y=ys, mode="lines+markers", name=mkey, line=dict(color=color, width=2.4))
                    )
            fig_g.add_hline(y=0.5, line_dash="dot", line_color="gray")
            fig_g.update_layout(
                yaxis_range=[0.0, 1.0],
                yaxis_title="Mean Gate g (0=Histori, 1=Future Weather)",
                xaxis_title="Horizon Prediksi",
                height=360,
                template="plotly_white",
            )
            st.plotly_chart(fig_g, width="stretch")

            st.divider()
            col_s4a, col_s4b = st.columns(2)
            s4_h = st.selectbox(
                "Pilih Horizon untuk Heatmap GAT & Feature Attention",
                options=s4_horizons,
                format_func=lambda h: f"h = +{h} jam",
                key="fusion_tab4_h",
            )
            h_s4 = s4_data["by_horizon"][str(s4_h)]
            st_names = s4_data.get("station_names", ["BMKG Sleman", "DTETI UGM", "Amaranta Prambanan"])

            with col_s4a:
                st.subheader(f"2. Koefisien GAT α_ij (3×3) — h = +{s4_h} jam")
                gat_choice = st.selectbox(
                    "Model GAT",
                    options=[k for k in ("B5_CIST_Gauss_Gated", "A8_CIST_K3_Gated", "B5_CIST_Gauss_Hist", "A6_CIST_K3_Hist") if k in h_s4],
                    key="fusion_tab4_gat",
                )
                mat = h_s4.get(gat_choice, {}).get("spatial_attention_3x3")
                if mat is not None:
                    arr = np.asarray(mat, dtype=np.float64)
                    fig_hm = go.Figure(
                        go.Heatmap(
                            z=arr,
                            x=st_names,
                            y=st_names,
                            text=[[f"{v:.3f}" for v in row] for row in arr],
                            texttemplate="%{text}",
                            colorscale="YlGnBu",
                            zmin=0.0,
                            zmax=max(0.6, float(arr.max())),
                        )
                    )
                    fig_hm.update_layout(
                        title=f"GAT Spatial Attention ({gat_choice})",
                        xaxis_title="Stasiun Sumber (j)",
                        yaxis_title="Stasiun Target (i)",
                        height=380,
                        template="plotly_white",
                    )
                    st.plotly_chart(fig_hm, width="stretch")

            with col_s4b:
                st.subheader(f"3. Feature Attention β_k — h = +{s4_h} jam")
                fa_dict = h_s4.get(gat_choice, {}).get("feature_attention")
                if isinstance(fa_dict, dict):
                    feats = list(fa_dict.keys())
                    wts = [float(fa_dict[f]) for f in feats]
                    fig_fa = go.Figure(
                        go.Bar(
                            x=feats,
                            y=wts,
                            text=[f"{w:.3f}" for w in wts],
                            textposition="outside",
                            marker_color="#16a085",
                        )
                    )
                    fig_fa.update_layout(
                        title=f"Feature Attention ({gat_choice})",
                        yaxis_range=[0.0, max(wts) * 1.25 if wts else 0.2],
                        height=380,
                        template="plotly_white",
                    )
                    st.plotly_chart(fig_fa, width="stretch")

    # ------------------------------------------------------------------
    # TAB 5: Graf K3 & Gaussian Kernel Prior
    # ------------------------------------------------------------------
    with tabs[4]:
        fig_graph, graph_df = station_graph_builder(dataset_mode="jogja", threshold_km=30.0)
        st.plotly_chart(fig_graph, width="stretch")
        st.subheader("Perbandingan Matriks Binary K3 vs Prior Jarak Gaussian (Eq. 2.4 & Eq. 3.3)")
        if isinstance(results, dict) and "gaussian_weights" in results:
            sigma_km = results.get("gaussian_sigma_km", 14.72)
            st.caption(
                f"Kernel Gaussian `A_ij = exp(-d² / (2σ²))` dengan `σ = median jarak = {sigma_km:.2f} km`: "
                "pasangan dekat (`BMKG Sleman ↔ DTETI UGM`, 4.36 km) mendapat prior spasial jauh lebih tinggi dibanding pasangan jauh (14.72–17.22 km)."
            )
            st_names = ["BMKG Sleman", "DTETI UGM", "Amaranta Prambanan"]
            gw = pd.DataFrame(results["gaussian_weights"], index=st_names, columns=st_names).round(4)
            st.dataframe(gw, width="stretch")
        st.dataframe(graph_df, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # TAB 6: Jalankan Eksperimen BAB 3 & Unduh PNG 300 DPI
    # ------------------------------------------------------------------
    with tabs[5]:
        st.subheader("🖼️ Galeri Grafik 300 DPI Siap Tempel Bab 4 Skripsi")
        if selected_run is not None:
            if st.button("🔄 Generate Ulang Grafik 300 DPI", key="regen_fusion_figs"):
                with st.spinner("Membuat grafik 300 DPI..."):
                    paths = generate_fusion_figures(selected_run, dpi=300)
                st.success(f"Berhasil membuat {len(paths)} grafik PNG di `{selected_run / 'figures'}`!")

            fig_dir = selected_run / "figures"
            specs = [
                ("fig_multi_horizon_comparison.png", "Perbandingan MAE & RMSE Lintas Horizon (H1 & H2)"),
                ("fig_s4_interpretability.png", "Interpretabilitas S4 (Gerbang Fusi g & Matriks GAT 3×3)"),
                ("fig1_jogja_graph.png", "Topologi 3 Stasiun Yogyakarta & Jarak Haversine"),
            ]
            cols = st.columns(2)
            for idx, (fname, caption) in enumerate(specs):
                fpath = fig_dir / fname
                with cols[idx % 2]:
                    st.markdown(f"**{caption}**")
                    if fpath.exists():
                        st.image(str(fpath), width="stretch")
                        st.download_button(
                            label=f"⬇️ Download {fname}",
                            data=fpath.read_bytes(),
                            file_name=f"{selected_run.name}_{fname}",
                            mime="image/png",
                            key=f"dl_fusion_{fname}",
                        )
                    else:
                        st.caption("Belum dibuat.")

        st.divider()
        st.subheader("🚀 Jalankan Suite Eksperimen BAB 3 Langsung dari Web")
        if read_only:
            st.info(
                "🔒 **Mode Demo Publik (`CIST_READ_ONLY=1`):** Training dinonaktifkan di server ini untuk "
                "menjaga kestabilan RAM/CPU VPS. Semua hasil eksperimen, grafik 300 DPI, dan prediksi live "
                "tetap dapat dieksplorasi secara penuh."
            )
            return
        with st.form("run_bab3_fusion_form"):
            r1, r2, r3 = st.columns(3)
            provider_sel = r1.selectbox(
                "Sumber Prakiraan Cuaca",
                options=["open_meteo", "bmkg", "oracle"],
                format_func=lambda p: {
                    "open_meteo": "Open-Meteo (Utama — Per Jam, As-Of)",
                    "bmkg": "BMKG adm4 (S1 — Per 3 Jam, As-Of)",
                    "oracle": "Oracle (S3 — Cuaca Aktual, Non-Operasional)",
                }[p],
            )
            horizons_sel = r2.multiselect(
                "Horizon Prediksi (Jam)",
                options=[1, 3, 6, 12, 24],
                default=[1, 3, 6],
            )
            lookback_sel = r3.selectbox("Lookback Window L (S2)", options=[12, 24], index=0)

            r4, r5, r6, r7 = st.columns(4)
            hidden_sel = r4.selectbox("Hidden Dim (Tabel 3.3)", options=[32, 64, 128], index=0)
            n_seeds = r5.number_input("Jumlah Random Seeds", min_value=1, max_value=5, value=3)
            epochs_sel = r6.number_input("Max Epochs", min_value=10, max_value=150, value=80)
            run_name = r7.text_input("Nama Folder Output", value=f"jogja_fusion_{provider_sel}")

            submitted = st.form_submit_button("▶️ Mulai Suite Eksperimen BAB 3", type="primary")

        if submitted:
            if not horizons_sel:
                st.error("Pilih minimal 1 horizon prediksi.")
                st.stop()
            out_dir = outputs_root / run_name.strip()
            seeds_args = [str(42 + i) for i in range(int(n_seeds))]
            cmd = [
                sys.executable,
                str(project_root / "scripts" / "run_jogja_fusion.py"),
                "--scrapped-dir",
                str(scrapped_dir),
                "--weather-provider",
                provider_sel,
                "--horizons",
                *[str(h) for h in sorted(horizons_sel)],
                "--lookback",
                str(int(lookback_sel)),
                "--hidden-dim",
                str(int(hidden_sel)),
                "--max-epochs",
                str(int(epochs_sel)),
                "--seeds",
                *seeds_args,
                "--output-dir",
                str(out_dir),
            ]
            with st.spinner(f"Menjalankan Suite BAB 3 ({run_name}) di GPU/CPU..."):
                proc = subprocess.run(cmd, cwd=str(project_root), capture_output=True, text=True)

            if proc.returncode == 0:
                st.success(f"Selesai! Hasil tersimpan di `{out_dir}`.")
                with st.expander("Lihat Log Terminal", expanded=True):
                    st.code(proc.stdout, language="text")
                st.info("Klik **Refresh Daftar Hasil** di sidebar kiri untuk melihat hasilnya.")
            else:
                st.error(f"Gagal (exit code {proc.returncode}).")
                st.code(proc.stderr or proc.stdout, language="text")
