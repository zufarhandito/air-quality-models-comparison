"""Publication-grade 300-DPI Matplotlib thesis plots for BAB 3 Yogyakarta Future Weather Fusion."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_multi_horizon_comparison(
    results: dict,
    save_path: str | Path,
    dpi: int = 300,
) -> Path:
    """Multi-horizon MAE & RMSE curves comparing H1 & H2 key models across horizons."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    horizons = sorted(int(h) for h in results["horizons"].keys())
    focus_models = [
        ("A1_Persistence", "A1: Persistence", "#7f8c8d", ":"),
        ("A2_GRU_Local_Hist", "A2: GRU Lokal (Hist)", "#95a5a6", "--"),
        ("A5_GRU_Multi_Future", "A5: GRU Multi + Weather", "#8e44ad", "-."),
        ("A6_CIST_K3_Hist", "A6: CIST-GNN K3 (Hist)", "#2980b9", "--"),
        ("A7_CIST_K3_Concat", "A7: CIST-GNN K3 + Concat", "#e67e22", "-"),
        ("A8_CIST_K3_Gated", "A8: CIST-GNN K3 + Gated", "#d63031", "-"),
        ("B5_CIST_Gauss_Gated", "B5: Gaussian GAT + Gated", "#16a085", "-"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=dpi)
    for ax, metric_key, ylabel in (
        (axes[0], "mae_mean", "MAE (µg/m³)"),
        (axes[1], "rmse_mean", "RMSE (µg/m³)"),
    ):
        for mkey, label, color, ls in focus_models:
            xs, ys = [], []
            for h in horizons:
                m_entry = results["horizons"][str(h)]["models"].get(mkey)
                if m_entry is not None:
                    xs.append(h)
                    ys.append(float(m_entry["overall"][metric_key]))
            if xs:
                ax.plot(xs, ys, marker="o", linewidth=1.8, linestyle=ls, color=color, label=label)
        ax.set_title(f"{ylabel} Lintas Horizon (Yogyakarta N=3)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Horizon Prediksi h (Jam)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(horizons)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8, loc="best")

    provider = results.get("weather_provider", "open_meteo")
    fig.suptitle(
        f"BAB 3 — Evaluasi Multi-Horizon H1 & H2 (Provider: {provider})",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_s4_gate_and_spatial_attention(
    s4_data: dict,
    save_path: str | Path,
    dpi: int = 300,
) -> Path:
    """S4 Interpretability figure: Adaptive Fusion Gate g across horizons + 3x3 GAT attention matrix."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    horizons = sorted(int(h) for h in s4_data.get("by_horizon", {}).keys())
    station_names = s4_data.get("station_names", ["BMKG Sleman", "DTETI UGM", "Amaranta Prambanan"])

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=dpi)

    # Left panel: Fusion Gate g (Future Weather weight) across horizons
    ax0 = axes[0]
    for mkey, label, color in (
        ("A8_CIST_K3_Gated", "A8: Binary K3 + Gated", "#d63031"),
        ("B5_CIST_Gauss_Gated", "B5: Gaussian GAT + Gated", "#16a085"),
    ):
        xs, ys = [], []
        for h in horizons:
            entry = s4_data["by_horizon"][str(h)].get(mkey, {})
            g_val = entry.get("fusion_gate_mean")
            if g_val is not None:
                xs.append(h)
                ys.append(float(g_val))
        if xs:
            ax0.plot(xs, ys, marker="s", linewidth=2.0, color=color, label=label)
    ax0.axhline(0.5, color="#7f8c8d", linestyle=":", linewidth=1.2, label="Seimbang (0.5)")
    ax0.set_ylim(0.0, 1.0)
    ax0.set_xticks(horizons)
    ax0.set_title("Bobot Gerbang Fusi g (Future Weather vs Hist)", fontsize=10.5, fontweight="bold")
    ax0.set_xlabel("Horizon Prediksi h (Jam)")
    ax0.set_ylabel("Rata-rata Gate g (0=Hist, 1=Future Weather)")
    ax0.grid(True, linestyle="--", alpha=0.35)
    ax0.legend(fontsize=8.5)

    # Right panel: 3x3 Gaussian GAT spatial attention heatmap at longest available horizon
    ax1 = axes[1]
    chosen_h = str(horizons[-1]) if horizons else None
    mat = None
    if chosen_h is not None:
        b5_entry = s4_data["by_horizon"][chosen_h].get("B5_CIST_Gauss_Gated", {})
        mat = b5_entry.get("spatial_attention_3x3")
    if mat is not None:
        arr = np.asarray(mat, dtype=np.float64)
        im = ax1.imshow(arr, cmap="YlGnBu", vmin=0.0, vmax=max(0.6, float(arr.max())))
        ax1.set_xticks(range(len(station_names)))
        ax1.set_yticks(range(len(station_names)))
        ax1.set_xticklabels(station_names, rotation=20, ha="right", fontsize=8.5)
        ax1.set_yticklabels(station_names, fontsize=8.5)
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                ax1.text(
                    j,
                    i,
                    f"{arr[i, j]:.3f}",
                    ha="center",
                    va="center",
                    color="white" if arr[i, j] > 0.4 else "#1f2937",
                    fontweight="bold",
                    fontsize=9,
                )
        fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label="Attention α_ij")
        ax1.set_title(f"Koefisien GAT α_ij (Gaussian GAT, h={chosen_h} jam)", fontsize=10.5, fontweight="bold")
        ax1.set_xlabel("Stasiun Sumber (j)")
        ax1.set_ylabel("Stasiun Target (i)")
    else:
        ax1.text(0.5, 0.5, "Matriks GAT tidak tersedia", ha="center", va="center")

    fig.suptitle("S4 — Analisis Interpretabilitas Internal Model Future Fusion", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fusion_figures(run_dir: str | Path, dpi: int = 300) -> dict[str, Path]:
    """Generate all 300-DPI thesis figures for a completed BAB 3 Yogyakarta Fusion run."""
    base = Path(run_dir)
    fig_dir = base / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, Path] = {}

    res_path = base / "fusion_results.json"
    if res_path.exists():
        results = json.loads(res_path.read_text(encoding="utf-8"))
        if results.get("horizons"):
            generated["fig_multi_horizon_comparison"] = plot_multi_horizon_comparison(
                results, fig_dir / "fig_multi_horizon_comparison.png", dpi=dpi
            )

    s4_path = base / "s4_interpretability.json"
    if s4_path.exists():
        s4_data = json.loads(s4_path.read_text(encoding="utf-8"))
        if s4_data.get("by_horizon"):
            generated["fig_s4_interpretability"] = plot_s4_gate_and_spatial_attention(
                s4_data, fig_dir / "fig_s4_interpretability.png", dpi=dpi
            )

    from cist_gnn.visualization.plots import plot_station_graph

    generated["fig1_jogja_graph"] = plot_station_graph(
        fig_dir / "fig1_jogja_graph.png", threshold_km=30.0, dpi=dpi, dataset="jogja"
    )
    return generated
