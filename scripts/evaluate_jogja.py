"""Evaluate or fine-tune the Beijing-trained CIST-GNN on the scraped Yogyakarta 3-station dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from cist_gnn.data.dataset import SlidingWindowSpatioTemporalDataset, create_dataloaders
from cist_gnn.data.jogja import (
    prepare_jogja_for_zeroshot,
    prepare_jogja_splits,
    scaler_from_checkpoint_dict,
)
from cist_gnn.data.stations import get_jogja_coordinates
from cist_gnn.graph.topology import build_station_graph
from cist_gnn.models.cist_gnn import CIST_GNN
from cist_gnn.training.metrics import compute_per_station_metrics, compute_regression_metrics
from cist_gnn.training.trainer import BaselineTrainer
from cist_gnn.utils.leakage import verify_baseline_no_leakage
from cist_gnn.utils.seed import resolve_device, seed_everything
from cist_gnn.visualization.plots import generate_all_figures


def _compute_persistence_baseline(
    norm_data: np.ndarray,
    scaler,
    lookback_window: int,
    forecast_horizon: int,
    station_names: list[str],
) -> dict[str, object]:
    """Compute naive persistence baseline (y_hat_{t+h} = y_t) on unscaled PM2.5."""
    ds = SlidingWindowSpatioTemporalDataset(
        norm_data,
        lookback_window=lookback_window,
        forecast_horizon=forecast_horizon,
    )
    y_true_list = []
    y_pers_list = []
    for idx in range(len(ds)):
        _, origin_i, target_i = ds.window_indices(idx)
        y_pers_list.append(norm_data[origin_i, :, 0])
        y_true_list.append(norm_data[target_i, :, 0])

    y_true_unscaled = scaler.inverse_transform_target(np.stack(y_true_list, axis=0))
    y_pers_unscaled = scaler.inverse_transform_target(np.stack(y_pers_list, axis=0))
    return {
        "overall_unscaled": compute_regression_metrics(y_true_unscaled, y_pers_unscaled),
        "per_station_unscaled": compute_per_station_metrics(
            y_true_unscaled, y_pers_unscaled, station_names
        ),
    }


def _load_pretrained_beijing_model(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[CIST_GNN, dict]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Pretrained checkpoint not found: {checkpoint_path.resolve()}. "
            "Train the Beijing baseline first with scripts/train_baseline.py."
        )
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    meta_path = checkpoint_path.parent / "run_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    model = CIST_GNN(
        num_features=len(ckpt.get("feature_names", range(9))),
        hidden_dim=int(meta.get("hidden_dim", 128)),
        gru_units=int(meta.get("gru_units", 128)),
        gat_heads=int(meta.get("gat_heads", 4)),
        gat_dropout=float(meta.get("gat_dropout", 0.2)),
        gat_add_self_loops=False,
        feature_attention_activation="softmax",
        prediction_head_type="linear",
        variant=meta.get("variant", "full"),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    return model, ckpt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate (zero-shot) or fine-tune Beijing-trained CIST-GNN on Yogyakarta scraped data."
    )
    parser.add_argument(
        "--mode",
        choices=["zeroshot", "finetune"],
        default="zeroshot",
        help="zeroshot: direct inference with frozen Beijing model & scaler; finetune: adapt Beijing weights to Jogja.",
    )
    parser.add_argument(
        "--scrapped-dir",
        type=Path,
        default=Path("data/scrapped"),
        help="Path to Yogyakarta scraped dataset folder (default: data/scrapped).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/beijing_baseline/best_model.pt"),
        help="Path to pretrained Beijing CIST-GNN checkpoint.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Destination folder for artifacts & PNG figures.",
    )
    parser.add_argument("--lookback", type=int, default=12, help="Lookback window hours (default: 12).")
    parser.add_argument("--horizon", type=int, default=1, help="Forecast horizon hours (default: 1).")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size (default: 16).")
    parser.add_argument("--lr", type=float, default=5e-4, help="Fine-tuning learning rate (default: 5e-4).")
    parser.add_argument("--max-epochs", type=int, default=100, help="Max epochs for fine-tuning (default: 100).")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience (default: 20).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cpu, or cuda.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = resolve_device(args.device)

    out_dir = args.output_dir or Path(
        f"outputs/jogja_{'zeroshot_beijing' if args.mode == 'zeroshot' else 'finetuned_beijing'}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build Yogyakarta 3-station graph (d < 30.0 km -> complete 3-node graph + self-loops)
    coords = get_jogja_coordinates()
    edge_index, adj, _ = build_station_graph(coords, threshold_km=30.0, add_self_loops=True)
    print(
        f"Mode: {args.mode} | Device: {device} | Jogja Graph: "
        f"N={adj.shape[0]} nodes, E={edge_index.shape[1]} directed edges"
    )

    model, ckpt = _load_pretrained_beijing_model(args.checkpoint, device)

    if args.mode == "zeroshot":
        beijing_scaler = scaler_from_checkpoint_dict(ckpt["scaler"])
        norm_data, raw_ds = prepare_jogja_for_zeroshot(args.scrapped_dir, beijing_scaler)

        ds = SlidingWindowSpatioTemporalDataset(
            norm_data,
            lookback_window=args.lookback,
            forecast_horizon=args.horizon,
            timestamps=raw_ds.timestamps_utc,
        )
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)

        trainer = BaselineTrainer(
            model=model,
            edge_index=edge_index,
            scaler=beijing_scaler,
            feature_names=raw_ds.feature_names,
            station_names=raw_ds.station_names,
            device=device,
        )
        eval_res = trainer.evaluate(loader)
        persistence = _compute_persistence_baseline(
            norm_data=norm_data,
            scaler=beijing_scaler,
            lookback_window=args.lookback,
            forecast_horizon=args.horizon,
            station_names=raw_ds.station_names,
        )

        # Also compute metrics strictly on the final 20% slice for apples-to-apples comparison with finetune
        n_total = len(norm_data)
        n_test = n_total - int(n_total * 0.65) - int(n_total * 0.15)
        test_slice_norm = norm_data[-n_test:]
        test_slice_ds = SlidingWindowSpatioTemporalDataset(
            test_slice_norm,
            lookback_window=args.lookback,
            forecast_horizon=args.horizon,
        )
        test_slice_eval = trainer.evaluate(DataLoader(test_slice_ds, batch_size=args.batch_size, shuffle=False))

        target_timestamps_wib = [
            raw_ds.timestamps_wib[ds.window_indices(i)[2]] for i in range(len(ds))
        ]

        (out_dir / "test_metrics.json").write_text(
            json.dumps(
                {
                    "test_mse_norm": eval_res.loss,
                    "overall_unscaled": eval_res.overall_metrics,
                    "per_station_unscaled": eval_res.per_station_metrics,
                    "final_20pct_unscaled": test_slice_eval.overall_metrics,
                    "persistence_baseline": persistence,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (out_dir / "feature_attributions.json").write_text(
            json.dumps(
                {
                    "global_mean": eval_res.mean_feature_attention,
                    "per_station": eval_res.station_feature_attention,
                    "per_lag": eval_res.lag_feature_attention,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        np.savez_compressed(
            out_dir / "test_predictions.npz",
            y_true=eval_res.y_true_unscaled.astype(np.float32),
            y_pred=eval_res.y_pred_unscaled.astype(np.float32),
            station_names=np.array(raw_ds.station_names),
            feature_names=np.array(raw_ds.feature_names),
            timestamps_wib=np.array(target_timestamps_wib),
        )
        metadata = {
            "dataset": "jogja",
            "source": "jogja_scrapped",
            "eval_mode": "zeroshot_from_beijing",
            "pretrained_checkpoint": str(args.checkpoint),
            "variant": "full",
            "humidity_feature": "RH",
            "scaler_type": "standard (beijing_frozen)",
            "imputation_method": "linear_bidirectional + beijing_mean_for_unobserved",
            "lookback_window": args.lookback,
            "forecast_horizon": args.horizon,
            "hidden_dim": model.hidden_dim,
            "gru_units": model.gru_units,
            "gat_heads": model.gat_heads,
            "distance_threshold_km": 30.0,
            "num_nodes": int(adj.shape[0]),
            "num_directed_edges": int(edge_index.shape[1]),
            "total_hours_aligned": int(len(norm_data)),
            "eval_windows": int(len(ds)),
            "time_range_wib": f"{raw_ds.timestamps_wib[0]} -> {raw_ds.timestamps_wib[-1]}",
            "observed_features": raw_ds.observed_features,
            "unobserved_features": raw_ds.unobserved_features,
            "per_station_raw_counts": raw_ds.per_station_raw_counts,
            "station_names": raw_ds.station_names,
            "feature_names": raw_ds.feature_names,
            "device": str(device),
        }
        (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        fig_paths = generate_all_figures(
            run_dir=out_dir,
            station_index=0,
            num_steps=min(200, len(ds)),
            threshold_km=30.0,
        )

        m = eval_res.overall_metrics
        pm = persistence["overall_unscaled"]
        print("\n=== ZERO-SHOT TRANSFER: Beijing CIST-GNN -> Yogyakarta (All 139 Hourly Windows) ===")
        print(f"MAE : {m['mae']:.4f} ug/m^3   (Persistence baseline: {pm['mae']:.4f})")
        print(f"RMSE: {m['rmse']:.4f} ug/m^3   (Persistence baseline: {pm['rmse']:.4f})")
        print(f"R^2 : {m['r2'] * 100:.2f}%         (Persistence baseline: {pm['r2'] * 100:.2f}%)")
        print(f"Final 20% slice R^2: {test_slice_eval.overall_metrics['r2'] * 100:.2f}%, "
              f"MAE: {test_slice_eval.overall_metrics['mae']:.4f}, "
              f"RMSE: {test_slice_eval.overall_metrics['rmse']:.4f}")
        print("Per-station unscaled metrics:")
        for sname, vals in eval_res.per_station_metrics.items():
            print(f"  {sname:20s}: MAE={vals['mae']:.2f}, RMSE={vals['rmse']:.2f}, R^2={vals['r2']*100:.2f}%")
        print(f"Saved artifacts & {len(fig_paths)} PNGs to: {out_dir.resolve()}")

    else:
        # Fine-tune Beijing-pretrained CIST-GNN on Yogyakarta chronological 65/15/20 splits
        splits, raw_ds = prepare_jogja_splits(
            scrapped_dir=args.scrapped_dir,
            train_ratio=0.65,
            val_ratio=0.15,
            test_ratio=0.20,
            scaler_type="standard",
            imputation_method="linear_bidirectional",
        )
        checks = verify_baseline_no_leakage(
            splits, lookback_window=args.lookback, forecast_horizon=args.horizon
        )
        print(f"Jogja Anti-Leakage Checks Passed: {checks}")
        print(
            f"Jogja Splits (hours): train={len(splits.train_data)}, "
            f"val={len(splits.val_data)}, test={len(splits.test_data)}"
        )

        train_loader, val_loader, test_loader = create_dataloaders(
            splits=splits,
            lookback_window=args.lookback,
            forecast_horizon=args.horizon,
            batch_size=args.batch_size,
        )

        trainer = BaselineTrainer(
            model=model,
            edge_index=edge_index,
            scaler=splits.scaler,
            feature_names=splits.feature_names,
            station_names=splits.station_names,
            learning_rate=args.lr,
            weight_decay=1e-5,
            max_epochs=args.max_epochs,
            early_stopping_patience=args.patience,
            device=device,
        )

        run_metadata = {
            "dataset": "jogja",
            "source": "jogja_scrapped",
            "eval_mode": "finetuned_from_beijing",
            "pretrained_checkpoint": str(args.checkpoint),
            "variant": "full",
            "humidity_feature": "RH",
            "scaler_type": "standard (jogja_train_only)",
            "imputation_method": "linear_bidirectional",
            "lookback_window": args.lookback,
            "forecast_horizon": args.horizon,
            "hidden_dim": model.hidden_dim,
            "gru_units": model.gru_units,
            "gat_heads": model.gat_heads,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "max_epochs": args.max_epochs,
            "early_stopping_patience": args.patience,
            "distance_threshold_km": 30.0,
            "num_nodes": int(adj.shape[0]),
            "num_directed_edges": int(edge_index.shape[1]),
            "train_timesteps": int(len(splits.train_data)),
            "val_timesteps": int(len(splits.val_data)),
            "test_timesteps": int(len(splits.test_data)),
            "time_range_wib": f"{raw_ds.timestamps_wib[0]} -> {raw_ds.timestamps_wib[-1]}",
            "observed_features": raw_ds.observed_features,
            "unobserved_features": raw_ds.unobserved_features,
            "per_station_raw_counts": raw_ds.per_station_raw_counts,
        }

        result = trainer.fit(
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            output_dir=out_dir,
            run_metadata=run_metadata,
            verbose=True,
        )

        # Attach persistence baseline & WIB timestamps for the held-out test split
        persistence = _compute_persistence_baseline(
            norm_data=splits.test_data,
            scaler=splits.scaler,
            lookback_window=args.lookback,
            forecast_horizon=args.horizon,
            station_names=splits.station_names,
        )
        metrics_json = json.loads((out_dir / "test_metrics.json").read_text(encoding="utf-8"))
        metrics_json["persistence_baseline"] = persistence
        (out_dir / "test_metrics.json").write_text(json.dumps(metrics_json, indent=2), encoding="utf-8")

        test_offset = len(splits.train_data) + len(splits.val_data)
        test_ds = test_loader.dataset
        target_timestamps_wib = [
            raw_ds.timestamps_wib[test_offset + test_ds.window_indices(i)[2]]
            for i in range(len(test_ds))
        ]
        np.savez_compressed(
            out_dir / "test_predictions.npz",
            y_true=result.test_evaluation.y_true_unscaled.astype(np.float32),
            y_pred=result.test_evaluation.y_pred_unscaled.astype(np.float32),
            station_names=np.array(splits.station_names),
            feature_names=np.array(splits.feature_names),
            timestamps_wib=np.array(target_timestamps_wib),
        )

        fig_paths = generate_all_figures(
            run_dir=out_dir,
            station_index=0,
            num_steps=min(200, len(test_ds)),
            threshold_km=30.0,
        )

        m = result.test_evaluation.overall_metrics
        pm = persistence["overall_unscaled"]
        print("\n=== FINE-TUNED TRANSFER: Beijing CIST-GNN -> Yogyakarta (Held-out 20% Test Split) ===")
        print(f"MAE : {m['mae']:.4f} ug/m^3   (Persistence baseline: {pm['mae']:.4f})")
        print(f"RMSE: {m['rmse']:.4f} ug/m^3   (Persistence baseline: {pm['rmse']:.4f})")
        print(f"R^2 : {m['r2'] * 100:.2f}%         (Persistence baseline: {pm['r2'] * 100:.2f}%)")
        print("Per-station unscaled metrics:")
        for sname, vals in result.test_evaluation.per_station_metrics.items():
            print(f"  {sname:20s}: MAE={vals['mae']:.2f}, RMSE={vals['rmse']:.2f}, R^2={vals['r2']*100:.2f}%")
        print(f"Saved artifacts & {len(fig_paths)} PNGs to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
