"""CLI entrypoint to train and evaluate Baseline CIST-GNN (Chauhan et al., 2026)."""

from __future__ import annotations

import argparse
from pathlib import Path

from cist_gnn.config import ExperimentConfig
from cist_gnn.data.dataset import create_dataloaders, generate_synthetic_beijing_data
from cist_gnn.data.preprocessing import prepare_beijing_splits
from cist_gnn.data.stations import get_beijing_coordinates
from cist_gnn.graph.topology import build_station_graph
from cist_gnn.models.cist_gnn import CIST_GNN
from cist_gnn.training.trainer import BaselineTrainer
from cist_gnn.utils.leakage import verify_baseline_no_leakage
from cist_gnn.utils.seed import resolve_device, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate CIST-GNN (Chauhan et al., 2026) on UCI Beijing or synthetic data."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/beijing_baseline.yaml"),
        help="Path to YAML configuration file.",
    )
    parser.add_argument("--data-dir", type=Path, default=None, help="Directory containing 12 PRSA_Data_*.csv files.")
    parser.add_argument(
        "--humidity-feature",
        choices=["RH", "DEWP", "PRES"],
        default=None,
        help="Feature #8 channel: RH (default, derived Relative Humidity), DEWP, or PRES.",
    )
    parser.add_argument(
        "--scaler",
        choices=["standard", "minmax"],
        default=None,
        help="Normalization strategy: standard (Z-score, paper default) or minmax.",
    )
    parser.add_argument(
        "--imputation",
        choices=["linear_bidirectional", "causal_ffill"],
        default=None,
        help="Missing value imputation: linear_bidirectional (paper default) or causal_ffill.",
    )
    parser.add_argument(
        "--variant",
        choices=["full", "without_gat", "without_gru", "without_feature_attention"],
        default=None,
        help="Model ablation variant (Chauhan et al., 2026 Table 5 & Table 6).",
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size (paper default: 32).")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate (paper default: 0.0005).")
    parser.add_argument("--max-epochs", type=int, default=None, help="Override max epochs (paper default: 150).")
    parser.add_argument("--patience", type=int, default=None, help="Override early stopping patience (paper default: 20).")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override output directory.")
    parser.add_argument("--device", type=str, default=None, help="Override device (auto, cpu, cuda).")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run using correlated synthetic 12-station hourly data (for fast smoke tests).",
    )
    parser.add_argument(
        "--synthetic-steps",
        type=int,
        default=400,
        help="Number of hourly timesteps when --synthetic is set (default: 400).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ExperimentConfig.from_yaml(args.config)

    if args.data_dir is not None:
        cfg.data.data_dir = str(args.data_dir)
    if args.humidity_feature is not None:
        cfg.data.humidity_feature = args.humidity_feature
    if args.scaler is not None:
        cfg.data.scaler_type = args.scaler
    if args.imputation is not None:
        cfg.data.imputation_method = args.imputation
    if args.variant is not None:
        cfg.model.variant = args.variant
    if args.batch_size is not None:
        cfg.training.batch_size = args.batch_size
    if args.lr is not None:
        cfg.training.learning_rate = args.lr
    if args.max_epochs is not None:
        cfg.training.max_epochs = args.max_epochs
    if args.patience is not None:
        cfg.training.early_stopping_patience = args.patience
    if args.output_dir is not None:
        cfg.training.output_dir = str(args.output_dir)
    if args.device is not None:
        cfg.training.device = args.device
    cfg.validate()

    seed_everything(cfg.seed)
    device = resolve_device(cfg.training.device)

    print(
        f"Device: {device} | Variant: {cfg.model.variant} | "
        f"Feature #8: {cfg.data.humidity_feature} | Scaler: {cfg.data.scaler_type} | "
        f"Imputation: {cfg.data.imputation_method}"
    )

    # 1. Load & preprocess data
    if args.synthetic:
        print(f"Generating synthetic 12-station dataset ({args.synthetic_steps} hourly steps)...")
        splits = generate_synthetic_beijing_data(
            num_timesteps=args.synthetic_steps,
            humidity_feature=cfg.data.humidity_feature,
            scaler_type=cfg.data.scaler_type,
            imputation_method=cfg.data.imputation_method,
            seed=cfg.seed,
            train_ratio=cfg.data.train_ratio,
            val_ratio=cfg.data.val_ratio,
            test_ratio=cfg.data.test_ratio,
        )
    else:
        print(f"Loading UCI Beijing CSVs from {cfg.data.data_dir} ...")
        splits = prepare_beijing_splits(
            data_dir=cfg.data.data_dir,
            humidity_feature=cfg.data.humidity_feature,
            train_ratio=cfg.data.train_ratio,
            val_ratio=cfg.data.val_ratio,
            test_ratio=cfg.data.test_ratio,
            scaler_type=cfg.data.scaler_type,
            imputation_method=cfg.data.imputation_method,
        )

    # 2. Enforce Data Leakage Checks
    checks = verify_baseline_no_leakage(
        splits,
        lookback_window=cfg.data.lookback_window,
        forecast_horizon=cfg.data.forecast_horizon,
    )
    print(f"Data Leakage Checks Passed: {checks}")
    print(
        f"Splits (timesteps): train={len(splits.train_data)}, "
        f"val={len(splits.val_data)}, test={len(splits.test_data)}"
    )

    # 3. Build geographic station graph (Haversine d(i, j) < 30.0 km + self-loops)
    coords = get_beijing_coordinates()
    edge_index, adj, _ = build_station_graph(
        coords=coords,
        threshold_km=cfg.graph.distance_threshold_km,
        add_self_loops=cfg.graph.add_self_loops,
    )
    print(
        f"Graph constructed: N={adj.shape[0]} nodes, E={edge_index.shape[1]} directed edges "
        f"(threshold<{cfg.graph.distance_threshold_km} km, self_loops={cfg.graph.add_self_loops})"
    )

    # 4. DataLoaders
    train_loader, val_loader, test_loader = create_dataloaders(
        splits=splits,
        lookback_window=cfg.data.lookback_window,
        forecast_horizon=cfg.data.forecast_horizon,
        batch_size=cfg.training.batch_size,
        num_workers=cfg.data.num_workers,
    )

    # 5. Model & Trainer
    model = CIST_GNN(
        num_features=cfg.model.num_features,
        hidden_dim=cfg.model.hidden_dim,
        gru_units=cfg.model.gru_units,
        gat_heads=cfg.model.gat_heads,
        gat_dropout=cfg.model.gat_dropout,
        gat_add_self_loops=not cfg.graph.add_self_loops,
        feature_attention_activation=cfg.model.feature_attention_activation,
        prediction_head_type=cfg.model.prediction_head_type,
        variant=cfg.model.variant,
    )

    trainer = BaselineTrainer(
        model=model,
        edge_index=edge_index,
        scaler=splits.scaler,
        feature_names=splits.feature_names,
        station_names=splits.station_names,
        learning_rate=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
        max_epochs=cfg.training.max_epochs,
        early_stopping_patience=cfg.training.early_stopping_patience,
        device=device,
    )

    run_metadata = {
        "source": "synthetic" if args.synthetic else "uci_beijing",
        "variant": cfg.model.variant,
        "humidity_feature": cfg.data.humidity_feature,
        "scaler_type": cfg.data.scaler_type,
        "imputation_method": cfg.data.imputation_method,
        "lookback_window": cfg.data.lookback_window,
        "forecast_horizon": cfg.data.forecast_horizon,
        "hidden_dim": cfg.model.hidden_dim,
        "gru_units": cfg.model.gru_units,
        "gat_heads": cfg.model.gat_heads,
        "gat_dropout": cfg.model.gat_dropout,
        "batch_size": cfg.training.batch_size,
        "learning_rate": cfg.training.learning_rate,
        "weight_decay": cfg.training.weight_decay,
        "max_epochs": cfg.training.max_epochs,
        "early_stopping_patience": cfg.training.early_stopping_patience,
        "distance_threshold_km": cfg.graph.distance_threshold_km,
        "num_nodes": int(adj.shape[0]),
        "num_directed_edges": int(edge_index.shape[1]),
        "train_timesteps": int(len(splits.train_data)),
        "val_timesteps": int(len(splits.val_data)),
        "test_timesteps": int(len(splits.test_data)),
    }

    result = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        output_dir=cfg.training.output_dir,
        run_metadata=run_metadata,
        verbose=True,
    )

    m = result.test_evaluation.overall_metrics
    print("\n=== Test Set Evaluation (Unscaled PM2.5, ug/m^3) ===")
    print(f"MAE : {m['mae']:.4f}   (Chauhan et al. 2026 Full CIST-GNN benchmark: 12.08)")
    print(f"RMSE: {m['rmse']:.4f}   (Chauhan et al. 2026 Full CIST-GNN benchmark: 21.66)")
    print(f"R^2 : {m['r2'] * 100:.2f}%  (Chauhan et al. 2026 Full CIST-GNN benchmark: 93.23%)")
    print("\n=== Mean Feature Attention Weights (sum = 1.0 for softmax) ===")
    for fname, weight in sorted(
        result.test_evaluation.mean_feature_attention.items(),
        key=lambda kv: kv[1],
        reverse=True,
    ):
        print(f"  {fname:>6s}: {weight:.4f}")
    if result.checkpoint_path is not None:
        from cist_gnn.visualization.plots import generate_all_figures

        fig_paths = generate_all_figures(
            run_dir=result.checkpoint_path.parent,
            threshold_km=cfg.graph.distance_threshold_km,
        )
        print(f"\nArtifacts saved to: {result.checkpoint_path.parent.resolve()}")
        print(f"Figures saved ({len(fig_paths)} PNGs, 300 DPI) in: {(result.checkpoint_path.parent / 'figures').resolve()}")


if __name__ == "__main__":
    main()
