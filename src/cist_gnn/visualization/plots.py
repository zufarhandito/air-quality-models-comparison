"""Publication-grade Matplotlib PNG plots mirroring Figures 1, 5, 6, 7 of Chauhan et al. (2026)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cist_gnn.data.stations import (
    BEIJING_STATIONS,
    JOGJA_STATIONS,
    get_beijing_coordinates,
    get_jogja_coordinates,
)
from cist_gnn.graph.topology import build_distance_adjacency

# Official test-set benchmarks reported in Chauhan et al. (2026, Table 4 & Table 6)
CHAUHAN_2026_BENCHMARK: dict[str, dict[str, float]] = {
    "ARIMA": {"r2_pct": 94.87, "mae": 15.30, "rmse": 22.10},
    "LSTM": {"r2_pct": 95.49, "mae": 11.50, "rmse": 17.80},
    "GRU": {"r2_pct": 95.58, "mae": 10.90, "rmse": 16.50},
    "Full CIST-GNN (Paper)": {"r2_pct": 93.23, "mae": 12.08, "rmse": 21.66},
    "Without GAT (Paper)": {"r2_pct": 95.64, "mae": 9.19, "rmse": 17.38},
    "Without GRU (Paper)": {"r2_pct": 92.37, "mae": 12.58, "rmse": 22.98},
    "Without Feature Attn (Paper)": {"r2_pct": 92.38, "mae": 12.90, "rmse": 22.98},
}


def plot_station_graph(
    save_path: str | Path,
    threshold_km: float = 30.0,
    dpi: int = 300,
    dataset: str = "beijing",
) -> Path:
    """Figure 1: Geographic monitoring network graph (Haversine d(i, j) < 30 km)."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    is_jogja = dataset.lower() == "jogja"
    stations = JOGJA_STATIONS if is_jogja else BEIJING_STATIONS
    coords = get_jogja_coordinates() if is_jogja else get_beijing_coordinates()
    adj, dist = build_distance_adjacency(coords, threshold_km=threshold_km, add_self_loops=False)
    lats = np.array([lat for lat, _ in coords])
    lons = np.array([lon for _, lon in coords])

    fig, ax = plt.subplots(figsize=(8.2, 6.4), dpi=dpi)

    # Draw undirected edges
    num_edges = 0
    for i in range(len(coords)):
        for j in range(i + 1, len(coords)):
            if adj[i, j] > 0:
                ax.plot(
                    [lons[i], lons[j]],
                    [lats[i], lats[j]],
                    color="#7f8c8d",
                    linewidth=1.5 if is_jogja else 1.1,
                    alpha=0.75 if is_jogja else 0.65,
                    zorder=1,
                )
                if is_jogja:
                    mid_lon = 0.5 * (lons[i] + lons[j])
                    mid_lat = 0.5 * (lats[i] + lats[j])
                    ax.text(
                        mid_lon,
                        mid_lat,
                        f"{dist[i, j]:.2f} km",
                        fontsize=8.5,
                        fontweight="bold",
                        color="#34495e",
                        ha="center",
                        va="center",
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#bdc3c7", alpha=0.9),
                        zorder=2,
                    )
                num_edges += 1

    # Draw station nodes
    node_color = "#16a085" if is_jogja else "#2e86ab"
    edge_color = "#0e6655" if is_jogja else "#1b4f72"
    ax.scatter(
        lons,
        lats,
        s=440 if is_jogja else 360,
        color=node_color,
        edgecolors=edge_color,
        linewidths=1.5,
        zorder=3,
    )

    # Custom non-overlapping label offsets for dense central Beijing nodes
    beijing_offsets = {
        3: (8, 8),
        4: (-58, 8),
        9: (10, -14),
        11: (-74, -14),
    }

    for idx, station in enumerate(stations):
        ax.text(
            lons[idx],
            lats[idx],
            str(idx),
            color="white",
            fontsize=9.5 if is_jogja else 9,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=4,
        )
        offset = (10, 8) if is_jogja else beijing_offsets.get(idx, (8, 6))
        ax.annotate(
            station.name,
            (lons[idx], lats[idx]),
            textcoords="offset points",
            xytext=offset,
            fontsize=9 if is_jogja else 8,
            fontweight="bold" if is_jogja else "normal",
            color="#2c3e50",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.8),
            zorder=5,
        )

    city_label = "Yogyakarta (Scrapped)" if is_jogja else "Beijing Multi-Site"
    ax.set_title(
        f"{city_label} Air Quality Monitoring Graph (d < {threshold_km:.0f} km, "
        f"N={len(coords)}, E={num_edges} undirected)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Longitude (°E)", fontsize=10)
    ax.set_ylabel("Latitude (°)" if is_jogja else "Latitude (°N)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.margins(0.18 if is_jogja else 0.14)

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_training_convergence(
    history: list[dict[str, float]],
    save_path: str | Path,
    best_epoch: int | None = None,
    dpi: int = 300,
) -> Path:
    """Figure 5: 3-panel training convergence (MSE Loss, Validation RMSE, Validation MAE)."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = [int(row["epoch"]) for row in history]
    train_mse = [float(row["train_loss"]) for row in history]
    val_mse = [float(row["val_loss"]) for row in history]
    val_rmse = [
        float(row.get("val_rmse", np.sqrt(max(float(row["val_loss"]), 0.0))))
        for row in history
    ]
    val_mae = [float(row["val_mae"]) for row in history] if "val_mae" in history[0] else None

    if best_epoch is None and val_mse:
        best_epoch = epochs[int(np.argmin(val_mse))]

    ncols = 3 if val_mae is not None else 2
    fig, axes = plt.subplots(1, ncols, figsize=(4.8 * ncols, 4.0), dpi=dpi)

    # Panel 1: Train & Val MSE Loss
    ax0 = axes[0]
    ax0.plot(epochs, train_mse, label="Train MSE", color="#1f77b4", linewidth=1.8)
    ax0.plot(epochs, val_mse, label="Val MSE", color="#d62728", linestyle="--", linewidth=1.6)
    if best_epoch is not None:
        ax0.axvline(best_epoch, color="#7f8c8d", linestyle=":", linewidth=1.2, label=f"Best (Ep {best_epoch})")
    ax0.set_title("Training & Validation Loss", fontsize=11, fontweight="bold")
    ax0.set_xlabel("Epoch")
    ax0.set_ylabel("MSE (Normalized)")
    ax0.grid(True, linestyle="--", alpha=0.35)
    ax0.legend(fontsize=8.5)

    # Panel 2: Validation RMSE
    ax1 = axes[1]
    ax1.plot(epochs, val_rmse, label="Val RMSE", color="#e67e22", linewidth=1.8)
    if best_epoch is not None:
        ax1.axvline(best_epoch, color="#7f8c8d", linestyle=":", linewidth=1.2)
    ax1.set_title("Validation RMSE over Epochs", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("RMSE (Normalized)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.5)

    # Panel 3: Validation MAE
    if val_mae is not None:
        ax2 = axes[2]
        ax2.plot(epochs, val_mae, label="Val MAE", color="#27ae60", linewidth=1.8)
        if best_epoch is not None:
            ax2.axvline(best_epoch, color="#7f8c8d", linestyle=":", linewidth=1.2)
        ax2.set_title("Validation MAE over Epochs", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("MAE (Normalized)")
        ax2.grid(True, linestyle="--", alpha=0.35)
        ax2.legend(fontsize=8.5)

    fig.suptitle("CIST-GNN Training Convergence Behavior", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_prediction_vs_actual(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    station_names: list[str],
    save_path: str | Path,
    station_index: int = 0,
    start_step: int = 0,
    num_steps: int = 200,
    dpi: int = 300,
) -> Path:
    """Figure 6: Actual vs Predicted PM2.5 concentration (ug/m^3) for a selected station."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    total_steps = y_true.shape[0]
    start = max(0, min(start_step, max(total_steps - 1, 0)))
    end = min(total_steps, start + num_steps)

    actual = y_true[start:end, station_index]
    pred = y_pred[start:end, station_index]
    x_axis = np.arange(start, end)
    station_label = (
        station_names[station_index]
        if 0 <= station_index < len(station_names)
        else f"Station {station_index}"
    )

    fig, ax = plt.subplots(figsize=(10.5, 4.2), dpi=dpi)
    ax.plot(x_axis, actual, label="Actual PM2.5", color="#2952a3", linewidth=1.4, alpha=0.9)
    ax.plot(
        x_axis,
        pred,
        label="Predicted PM2.5 (CIST-GNN)",
        color="#d63031",
        linestyle="--",
        linewidth=1.5,
        alpha=0.9,
    )

    ax.set_title(
        f"PM2.5 Prediction vs Actual — Station {station_index} ({station_label})",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Test Time Step (Hours)", fontsize=10)
    ax.set_ylabel("PM2.5 Concentration (µg/m³)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=9.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_feature_importance(
    mean_feature_attention: dict[str, float],
    save_path: str | Path,
    dpi: int = 300,
) -> Path:
    """Figure 7: Interpretable Feature Attention Weights bar chart."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    features = list(mean_feature_attention.keys())
    weights = [float(mean_feature_attention[f]) for f in features]

    fig, ax = plt.subplots(figsize=(9.2, 4.6), dpi=dpi)
    bars = ax.bar(features, weights, color="#16a085", edgecolor="#0e6655", linewidth=0.8, width=0.68)

    max_w = max(weights) if weights else 0.15
    for bar, w in zip(bars, weights):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            w + max_w * 0.025,
            f"{w:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#2c3e50",
        )

    ax.set_title(
        "Interpretable Feature Attention Weights (CIST-GNN Feature Importance)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Input Environmental & Pollutant Features", fontsize=10)
    ax.set_ylabel("Average Attention Weight", fontsize=10)
    ax.set_ylim(0.0, max_w * 1.18)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    plt.xticks(rotation=30, ha="right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_figures(
    run_dir: str | Path,
    station_index: int = 0,
    start_step: int = 0,
    num_steps: int = 200,
    threshold_km: float = 30.0,
    dpi: int = 300,
) -> dict[str, Path]:
    """Generate all thesis-ready PNG figures (Fig 1, 5, 6, 7) from a completed training directory."""
    base = Path(run_dir)
    fig_dir = base / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    generated: dict[str, Path] = {}

    # Load optional run metadata first so Figure 1 auto-detects dataset ("beijing" vs "jogja")
    best_epoch: int | None = None
    dataset_name = "beijing"
    meta_path = base / "run_metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        best_epoch = meta.get("best_epoch")
        dataset_name = str(meta.get("dataset", "beijing"))

    # Figure 1: Station Graph
    generated["fig1_station_graph"] = plot_station_graph(
        fig_dir / "fig1_station_graph.png",
        threshold_km=threshold_km,
        dpi=dpi,
        dataset=dataset_name,
    )

    # Figure 5: Training Convergence
    history_path = base / "history.json"
    if history_path.exists():
        history = json.loads(history_path.read_text(encoding="utf-8"))
        if history:
            generated["fig5_training_convergence"] = plot_training_convergence(
                history=history,
                save_path=fig_dir / "fig5_training_convergence.png",
                best_epoch=best_epoch,
                dpi=dpi,
            )

    # Figure 6: Prediction vs Actual
    preds_path = base / "test_predictions.npz"
    if preds_path.exists():
        data = np.load(preds_path, allow_pickle=False)
        y_true = data["y_true"]
        y_pred = data["y_pred"]
        station_names = [str(s) for s in data["station_names"].tolist()]
        generated["fig6_prediction_vs_actual"] = plot_prediction_vs_actual(
            y_true=y_true,
            y_pred=y_pred,
            station_names=station_names,
            save_path=fig_dir / "fig6_prediction_vs_actual.png",
            station_index=station_index,
            start_step=start_step,
            num_steps=num_steps,
            dpi=dpi,
        )

    # Figure 7: Feature Importance
    attn_path = base / "feature_attributions.json"
    if attn_path.exists():
        attn = json.loads(attn_path.read_text(encoding="utf-8"))
        if "global_mean" in attn:
            generated["fig7_feature_importance"] = plot_feature_importance(
                mean_feature_attention=attn["global_mean"],
                save_path=fig_dir / "fig7_feature_importance.png",
                dpi=dpi,
            )

    return generated
