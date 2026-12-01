"""CLI runner for BAB 3 Full Experimental Suite (H1 Future Weather Fusion, H2 Spatial GAT, S1/S3/S4)."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from cist_gnn.data.jogja_fusion import (
    PreparedJogjaFusionData,
    create_jogja_fusion_dataloaders,
    prepare_jogja_fusion_data,
)
from cist_gnn.data.stations import get_jogja_coordinates
from cist_gnn.graph.topology import build_gaussian_distance_weights
from cist_gnn.models.thesis_models import (
    BAB3_MODEL_SPECS,
    build_bab3_model,
    count_trainable_parameters,
)
from cist_gnn.training.metrics import compute_per_station_metrics, compute_regression_metrics
from cist_gnn.training.stats import benjamini_hochberg_fdr, diebold_mariano_test
from cist_gnn.training.trainer import EarlyStopping
from cist_gnn.utils.seed import resolve_device, seed_everything
from cist_gnn.visualization.fusion_plots import generate_fusion_figures

# Structured paired hypothesis comparisons from BAB 3 §3.5.2 (H1) & §3.5.3 (H2)
HYPOTHESIS_PAIRS: list[tuple[str, str, str, str]] = [
    # (hypothesis_group, label, model_1, model_2) -> negative mean_diff means model_1 beats model_2
    ("H1", "A7 (K3 Concat) vs A6 (K3 Hist)", "A7_CIST_K3_Concat", "A6_CIST_K3_Hist"),
    ("H1", "A8 (K3 Gated) vs A6 (K3 Hist)", "A8_CIST_K3_Gated", "A6_CIST_K3_Hist"),
    ("H1", "A8 (K3 Gated) vs A7 (K3 Concat)", "A8_CIST_K3_Gated", "A7_CIST_K3_Concat"),
    ("H1", "B5 (Gauss Gated) vs B5 (Gauss Hist)", "B5_CIST_Gauss_Gated", "B5_CIST_Gauss_Hist"),
    ("H1", "A3 (GRU Lokal+Wx) vs A2 (GRU Lokal)", "A3_GRU_Local_Future", "A2_GRU_Local_Hist"),
    ("H1", "A5 (GRU Multi+Wx) vs A4 (GRU Multi)", "A5_GRU_Multi_Future", "A4_GRU_Multi_Hist"),
    ("H2", "B2 (GRU Multi) vs B1 (GRU Lokal) [Hist]", "A4_GRU_Multi_Hist", "A2_GRU_Local_Hist"),
    ("H2", "B2+ (GRU Multi+Wx) vs B1+ (GRU Lokal+Wx)", "A5_GRU_Multi_Future", "A3_GRU_Local_Future"),
    ("H2", "B4+ (K3 Gated) vs B2+ (GRU Multi+Wx)", "A8_CIST_K3_Gated", "A5_GRU_Multi_Future"),
    ("H2", "B5+ (Gauss Gated) vs B2+ (GRU Multi+Wx)", "B5_CIST_Gauss_Gated", "A5_GRU_Multi_Future"),
    ("H2", "B5+ (Gauss Gated) vs B3+ (No-GAT+Wx)", "B5_CIST_Gauss_Gated", "B3_NoGAT_Future"),
    ("H2", "B5+ (Gauss Gated) vs B4+ (K3 Gated)", "B5_CIST_Gauss_Gated", "A8_CIST_K3_Gated"),
]


def _train_single_seed(
    model_key: str,
    data: PreparedJogjaFusionData,
    adj_binary: torch.Tensor,
    adj_gaussian: torch.Tensor,
    hidden_dim: int,
    gat_heads: int,
    dropout: float,
    lr: float,
    weight_decay: float,
    batch_size: int,
    max_epochs: int,
    patience: int,
    seed: int,
    device: torch.device,
) -> dict:
    seed_everything(seed)
    n_stations = len(data.station_names)
    model = build_bab3_model(
        model_key=model_key,
        num_stations=n_stations,
        num_hist_features=len(data.hist_feature_names),
        num_future_features=len(data.future_feature_names),
        num_calendar_features=len(data.calendar_feature_names),
        hidden_dim=hidden_dim,
        gat_heads=gat_heads,
        dropout=dropout,
    ).to(device)

    param_count = count_trainable_parameters(model)
    graph_mode = BAB3_MODEL_SPECS[model_key]["graph"]
    adj_tensor = (adj_gaussian if graph_mode == "gaussian_gat" else adj_binary).to(device)

    train_loader, val_loader, test_loader = create_jogja_fusion_dataloaders(data, batch_size=batch_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()
    early_stopper = EarlyStopping(patience=patience)

    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for x_h, w_f, c_cal, y_t in train_loader:
            x_h, w_f, c_cal, y_t = x_h.to(device), w_f.to(device), c_cal.to(device), y_t.to(device)
            optimizer.zero_grad()
            preds, _ = model(x_h, w_f, c_cal, adj_tensor)
            loss = criterion(preds, y_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        model.eval()
        val_loss_sum, val_n = 0.0, 0
        with torch.no_grad():
            for x_h, w_f, c_cal, y_t in val_loader:
                x_h, w_f, c_cal, y_t = x_h.to(device), w_f.to(device), c_cal.to(device), y_t.to(device)
                preds, _ = model(x_h, w_f, c_cal, adj_tensor)
                bs = x_h.shape[0]
                val_loss_sum += float(criterion(preds, y_t).item()) * bs
                val_n += bs
        val_mse = val_loss_sum / max(val_n, 1)

        if early_stopper.step(val_mse):
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
        if early_stopper.should_stop:
            break

    # Evaluate best checkpoint on identical un-imputed Test set
    model.load_state_dict(best_state)
    model.eval()

    preds_norm_list: list[np.ndarray] = []
    feat_attn_list: list[np.ndarray] = []
    spat_attn_list: list[np.ndarray] = []
    gate_list: list[np.ndarray] = []

    with torch.no_grad():
        for x_h, w_f, c_cal, _ in test_loader:
            x_h, w_f, c_cal = x_h.to(device), w_f.to(device), c_cal.to(device)
            preds, diag = model(x_h, w_f, c_cal, adj_tensor)
            preds_norm_list.append(preds.cpu().numpy())
            if diag["feature_attn"] is not None:
                feat_attn_list.append(diag["feature_attn"].cpu().numpy())
            if diag["spatial_attn"] is not None:
                spat_attn_list.append(diag["spatial_attn"].cpu().numpy())
            if diag["fusion_gate"] is not None:
                gate_list.append(diag["fusion_gate"].cpu().numpy())

    preds_norm = np.concatenate(preds_norm_list, axis=0)[..., 0]  # [M, N]
    y_pred_unscaled = data.hist_scaler.inverse_transform_channel(preds_norm, channel_pos=0)
    y_true_unscaled = data.test.y_target_raw

    overall = compute_regression_metrics(y_true_unscaled, y_pred_unscaled)
    per_station = compute_per_station_metrics(y_true_unscaled, y_pred_unscaled, data.station_names)

    feat_attn_mean = (
        np.concatenate(feat_attn_list, axis=0).mean(axis=(0, 1, 2)) if feat_attn_list else None
    )
    spat_attn_mean = (
        np.concatenate(spat_attn_list, axis=0).mean(axis=(0, 1)) if spat_attn_list else None
    )
    gate_arr = np.concatenate(gate_list, axis=0) if gate_list else None  # [M, N, D]
    gate_mean = float(gate_arr.mean()) if gate_arr is not None else None
    gate_per_station = (
        {s: float(gate_arr[:, i, :].mean()) for i, s in enumerate(data.station_names)}
        if gate_arr is not None
        else None
    )

    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "param_count": param_count,
        "state_dict": {k: v.detach().cpu() for k, v in best_state.items()},
        "overall": overall,
        "per_station": per_station,
        "y_pred_unscaled": y_pred_unscaled,
        "feature_attn": feat_attn_mean,
        "spatial_attn": spat_attn_mean,
        "fusion_gate_mean": gate_mean,
        "fusion_gate_per_station": gate_per_station,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run BAB 3 Yogyakarta Future Weather Fusion & Spatial GAT Controlled Suite."
    )
    parser.add_argument("--scrapped-dir", type=Path, default=Path("data/scrapped"))
    parser.add_argument(
        "--horizons",
        type=int,
        nargs="+",
        default=[1, 3, 6],
        help="Forecast horizons in hours (e.g., 1 3 6 or 1 3 6 12 24).",
    )
    parser.add_argument("--lookback", type=int, default=12, help="Lookback window L (12 or 24).")
    parser.add_argument(
        "--weather-provider",
        choices=["open_meteo", "bmkg", "oracle"],
        default="open_meteo",
        help="Future weather source: open_meteo (primary), bmkg (S1), or oracle (S3 non-operational).",
    )
    parser.add_argument("--hidden-dim", type=int, default=32, help="Hidden dim (32, 64, or 128).")
    parser.add_argument("--gat-heads", type=int, default=4, help="GAT attention heads (2 or 4).")
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 43, 44],
        help="Random seeds for multi-seed mean +/- std (Table 3.3 recommends 5 seeds).",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/jogja_fusion_open_meteo"))
    parser.add_argument(
        "--checkpoint-models",
        type=str,
        nargs="*",
        default=["B5_CIST_Gauss_Gated"],
        help="Model keys whose ensemble checkpoints + scalers are saved to <output-dir>/checkpoints/ for live inference.",
    )
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    coords = get_jogja_coordinates()
    gauss_weights, dist_mat, sigma_km = build_gaussian_distance_weights(coords, add_self_loops=True)
    binary_weights = np.ones_like(gauss_weights, dtype=np.float32)

    adj_binary = torch.from_numpy(binary_weights)
    adj_gaussian = torch.from_numpy(gauss_weights)

    print(
        f"=== BAB 3 Yogyakarta Future Fusion Suite ===\n"
        f"Device: {device} | Provider: {args.weather_provider} | Horizons: {args.horizons} | "
        f"L={args.lookback}h | Hidden={args.hidden_dim} | Seeds={args.seeds}\n"
        f"Gaussian GAT sigma={sigma_km:.2f} km | A_ij off-diag: "
        f"Sleman-UGM={gauss_weights[0,1]:.3f}, UGM-Prambanan={gauss_weights[1,2]:.3f}, "
        f"Sleman-Prambanan={gauss_weights[0,2]:.3f}"
    )

    all_results: dict = {
        "dataset": "jogja_fusion",
        "weather_provider": args.weather_provider,
        "is_operational": args.weather_provider != "oracle",
        "lookback_window": args.lookback,
        "hidden_dim": args.hidden_dim,
        "gat_heads": args.gat_heads,
        "dropout": args.dropout,
        "seeds": args.seeds,
        "gaussian_sigma_km": sigma_km,
        "gaussian_weights": gauss_weights.tolist(),
        "distance_matrix_km": dist_mat.tolist(),
        "horizons": {},
        "skipped_horizons": {},
    }
    s4_interpretability: dict = {
        "station_names": [],
        "hist_feature_names": [],
        "by_horizon": {},
    }
    dm_rows: list[dict] = []

    for h in args.horizons:
        try:
            data = prepare_jogja_fusion_data(
                scrapped_dir=args.scrapped_dir,
                horizon=h,
                lookback_window=args.lookback,
                weather_provider=args.weather_provider,
            )
        except ValueError as exc:
            print(f"[SKIP h={h}h] {exc}")
            all_results["skipped_horizons"][str(h)] = str(exc)
            continue

        s4_interpretability["station_names"] = data.station_names
        s4_interpretability["hist_feature_names"] = data.hist_feature_names
        s4_interpretability["by_horizon"][str(h)] = {}

        print(
            f"\n--- Horizon h={h}h | Samples: train={len(data.train.y_target_raw)}, "
            f"val={len(data.val.y_target_raw)}, test={len(data.test.y_target_raw)} "
            f"(gap={data.gap_hours_used}h) ---"
        )

        y_true = data.test.y_target_raw  # [M, N]
        y_pers = data.test.y_origin_raw  # [M, N]
        pers_overall = compute_regression_metrics(y_true, y_pers)
        pers_station = compute_per_station_metrics(y_true, y_pers, data.station_names)

        horizon_models: dict[str, dict] = {
            "A1_Persistence": {
                "label": "A1: Persistence (naif)",
                "param_count": 0,
                "overall": {
                    "mae_mean": pers_overall["mae"],
                    "mae_std": 0.0,
                    "rmse_mean": pers_overall["rmse"],
                    "rmse_std": 0.0,
                    "r2_mean": pers_overall["r2"],
                    "r2_std": 0.0,
                },
                "per_station": {
                    s: {
                        "mae_mean": v["mae"],
                        "rmse_mean": v["rmse"],
                        "r2_mean": v["r2"],
                    }
                    for s, v in pers_station.items()
                },
            }
        }
        ens_preds: dict[str, np.ndarray] = {"A1_Persistence": y_pers}
        print(
            f"  {'A1_Persistence':22s} | MAE={pers_overall['mae']:.3f} | "
            f"RMSE={pers_overall['rmse']:.3f} | R2={pers_overall['r2']*100:6.2f}%"
        )

        for model_key, spec in BAB3_MODEL_SPECS.items():
            seed_runs = [
                _train_single_seed(
                    model_key=model_key,
                    data=data,
                    adj_binary=adj_binary,
                    adj_gaussian=adj_gaussian,
                    hidden_dim=args.hidden_dim,
                    gat_heads=args.gat_heads,
                    dropout=args.dropout,
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                    batch_size=args.batch_size,
                    max_epochs=args.max_epochs,
                    patience=args.patience,
                    seed=s,
                    device=device,
                )
                for s in args.seeds
            ]

            maes = [r["overall"]["mae"] for r in seed_runs]
            rmses = [r["overall"]["rmse"] for r in seed_runs]
            r2s = [r["overall"]["r2"] for r in seed_runs]
            y_pred_ens = np.mean([r["y_pred_unscaled"] for r in seed_runs], axis=0)
            ens_preds[model_key] = y_pred_ens

            per_st_agg = {}
            for sname in data.station_names:
                per_st_agg[sname] = {
                    "mae_mean": float(np.mean([r["per_station"][sname]["mae"] for r in seed_runs])),
                    "mae_std": float(np.std([r["per_station"][sname]["mae"] for r in seed_runs])),
                    "rmse_mean": float(np.mean([r["per_station"][sname]["rmse"] for r in seed_runs])),
                    "r2_mean": float(np.mean([r["per_station"][sname]["r2"] for r in seed_runs])),
                }

            horizon_models[model_key] = {
                "label": spec["label"],
                "param_count": seed_runs[0]["param_count"],
                "mean_best_epoch": float(np.mean([r["best_epoch"] for r in seed_runs])),
                "overall": {
                    "mae_mean": float(np.mean(maes)),
                    "mae_std": float(np.std(maes)),
                    "rmse_mean": float(np.mean(rmses)),
                    "rmse_std": float(np.std(rmses)),
                    "r2_mean": float(np.mean(r2s)),
                    "r2_std": float(np.std(r2s)),
                },
                "per_station": per_st_agg,
            }

            # S4 Interpretability averages across seeds
            s4_entry: dict[str, object] = {}
            if seed_runs[0]["feature_attn"] is not None:
                fa_avg = np.mean([r["feature_attn"] for r in seed_runs], axis=0)
                s4_entry["feature_attention"] = {
                    fname: float(fa_avg[i]) for i, fname in enumerate(data.hist_feature_names)
                }
            if seed_runs[0]["spatial_attn"] is not None:
                sa_avg = np.mean([r["spatial_attn"] for r in seed_runs], axis=0)
                s4_entry["spatial_attention_3x3"] = sa_avg.tolist()
            if seed_runs[0]["fusion_gate_mean"] is not None:
                s4_entry["fusion_gate_mean"] = float(np.mean([r["fusion_gate_mean"] for r in seed_runs]))
                s4_entry["fusion_gate_per_station"] = {
                    sname: float(np.mean([r["fusion_gate_per_station"][sname] for r in seed_runs]))
                    for sname in data.station_names
                }
            if s4_entry:
                s4_interpretability["by_horizon"][str(h)][model_key] = s4_entry

            # Save compact ensemble checkpoint + scalers for operational live forecasting
            if args.checkpoint_models and model_key in args.checkpoint_models:
                ckpt_dir = out_dir / "checkpoints"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                ckpt_payload = {
                    "model_key": model_key,
                    "label": spec["label"],
                    "horizon": int(h),
                    "lookback_window": int(args.lookback),
                    "weather_provider": args.weather_provider,
                    "model_kwargs": {
                        "num_stations": len(data.station_names),
                        "num_hist_features": len(data.hist_feature_names),
                        "num_future_features": len(data.future_feature_names),
                        "num_calendar_features": len(data.calendar_feature_names),
                        "hidden_dim": int(args.hidden_dim),
                        "gat_heads": int(args.gat_heads),
                        "dropout": float(args.dropout),
                    },
                    "seeds": [int(r["seed"]) for r in seed_runs],
                    "seed_states": [r["state_dict"] for r in seed_runs],
                    "hist_scaler": data.hist_scaler.to_dict(),
                    "future_scaler": data.future_scaler.to_dict(),
                    "graph_mode": spec["graph"],
                    "adj_weights": (
                        gauss_weights if spec["graph"] == "gaussian_gat" else binary_weights
                    ).tolist(),
                    "gaussian_sigma_km": float(sigma_km),
                    "station_names": list(data.station_names),
                    "hist_feature_names": list(data.hist_feature_names),
                    "future_feature_names": list(data.future_feature_names),
                    "calendar_feature_names": list(data.calendar_feature_names),
                    "train_time_range_wib": data.time_range_wib,
                    "test_metrics": horizon_models[model_key]["overall"],
                }
                torch.save(ckpt_payload, ckpt_dir / f"{model_key}_h{h}.pt")

            print(
                f"  {model_key:22s} | MAE={np.mean(maes):.3f}±{np.std(maes):.2f} | "
                f"RMSE={np.mean(rmses):.3f}±{np.std(rmses):.2f} | "
                f"R2={np.mean(r2s)*100:6.2f}% | params={seed_runs[0]['param_count']}"
            )

        # Save ensemble predictions for interactive Actual vs Predicted plotting
        npz_payload: dict[str, np.ndarray] = {
            "y_true": y_true.astype(np.float32),
            "station_names": np.array(data.station_names),
            "timestamps_wib": np.array(data.test.target_timestamps_wib),
        }
        for mkey, pred_arr in ens_preds.items():
            npz_payload[f"pred__{mkey}"] = pred_arr.astype(np.float32)
        np.savez_compressed(out_dir / f"predictions_h{h}.npz", **npz_payload)

        # Paired Diebold-Mariano tests for H1 & H2 at horizon h
        for h_group, pair_label, m1, m2 in HYPOTHESIS_PAIRS:
            if m1 in ens_preds and m2 in ens_preds:
                dm_mae = diebold_mariano_test(y_true, ens_preds[m1], ens_preds[m2], horizon=h, loss="mae")
                dm_mse = diebold_mariano_test(y_true, ens_preds[m1], ens_preds[m2], horizon=h, loss="mse")
                dm_rows.append(
                    {
                        "horizon": h,
                        "hypothesis": h_group,
                        "comparison": pair_label,
                        "model_1": m1,
                        "model_2": m2,
                        "mae_diff_m1_minus_m2": dm_mae["mean_diff"],
                        "dm_stat_mae": dm_mae["dm_stat"],
                        "p_value_mae": dm_mae["p_value"],
                        "dm_stat_mse": dm_mse["dm_stat"],
                        "p_value_mse": dm_mse["p_value"],
                        "n_test_steps": int(dm_mae["n"]),
                    }
                )

        all_results["horizons"][str(h)] = {
            "audit": data.audit_summary,
            "time_range_wib": data.time_range_wib,
            "models": horizon_models,
        }

    # Benjamini-Hochberg FDR correction across all DM tests
    if dm_rows:
        q_mae = benjamini_hochberg_fdr([r["p_value_mae"] for r in dm_rows])
        q_mse = benjamini_hochberg_fdr([r["p_value_mse"] for r in dm_rows])
        for idx, row in enumerate(dm_rows):
            row["q_fdr_mae"] = q_mae[idx]
            row["significant_fdr_mae"] = bool(q_mae[idx] < 0.05)
            row["q_fdr_mse"] = q_mse[idx]
            row["significant_fdr_mse"] = bool(q_mse[idx] < 0.05)

    (out_dir / "fusion_results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    (out_dir / "dm_fdr_tests.json").write_text(json.dumps(dm_rows, indent=2), encoding="utf-8")
    (out_dir / "s4_interpretability.json").write_text(
        json.dumps(s4_interpretability, indent=2), encoding="utf-8"
    )

    # Also write run_metadata.json and summary test_metrics.json for unified dashboard discovery
    first_h = str(sorted(int(k) for k in all_results["horizons"].keys())[0]) if all_results["horizons"] else None
    best_model_key = None
    best_mae = float("inf")
    if first_h is not None:
        for mk, mv in all_results["horizons"][first_h]["models"].items():
            if mv["overall"]["mae_mean"] < best_mae:
                best_mae = mv["overall"]["mae_mean"]
                best_model_key = mk

    summary_metrics = {}
    if first_h is not None and best_model_key is not None:
        bm = all_results["horizons"][first_h]["models"][best_model_key]
        summary_metrics = {
            "primary_horizon": int(first_h),
            "best_model": best_model_key,
            "overall_unscaled": {
                "mae": bm["overall"]["mae_mean"],
                "rmse": bm["overall"]["rmse_mean"],
                "r2": bm["overall"]["r2_mean"],
            },
        }
    (out_dir / "test_metrics.json").write_text(json.dumps(summary_metrics, indent=2), encoding="utf-8")

    metadata = {
        "dataset": "jogja_fusion",
        "source": f"jogja_scrapped_{args.weather_provider}",
        "eval_mode": f"bab3_fusion_{args.weather_provider}",
        "weather_provider": args.weather_provider,
        "is_operational": args.weather_provider != "oracle",
        "horizons_completed": sorted(int(k) for k in all_results["horizons"].keys()),
        "lookback_window": args.lookback,
        "hidden_dim": args.hidden_dim,
        "gat_heads": args.gat_heads,
        "dropout": args.dropout,
        "seeds": args.seeds,
        "gaussian_sigma_km": sigma_km,
        "device": str(device),
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    fig_paths = generate_fusion_figures(out_dir, dpi=300)
    print(f"\nDone! Saved BAB 3 suite artifacts & {len(fig_paths)} PNGs (300 DPI) to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
