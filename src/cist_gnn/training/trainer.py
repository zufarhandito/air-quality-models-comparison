"""Training, early stopping, evaluation, prediction export, and attribution export for CIST-GNN."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from cist_gnn.data.preprocessing import TargetScaler
from cist_gnn.models.cist_gnn import CIST_GNN
from cist_gnn.training.metrics import (
    compute_per_station_metrics,
    compute_regression_metrics,
)


class EarlyStopping:
    """Monitor validation loss and trigger early stopping after `patience` non-improving epochs."""

    def __init__(self, patience: int = 20, min_delta: float = 0.0) -> None:
        if patience < 1:
            raise ValueError("patience must be >= 1")
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss: float = float("inf")
        self.counter: int = 0
        self.should_stop: bool = False

    def step(self, val_loss: float) -> bool:
        """Update state with latest validation loss. Returns True if this is a new best."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False


@dataclass
class EvaluationResult:
    loss: float
    overall_metrics: dict[str, float]
    per_station_metrics: dict[str, dict[str, float]]
    mean_feature_attention: dict[str, float]
    station_feature_attention: dict[str, dict[str, float]]
    lag_feature_attention: list[dict[str, float]]
    y_true_unscaled: np.ndarray  # [M, N]
    y_pred_unscaled: np.ndarray  # [M, N]


@dataclass
class TrainingResult:
    best_epoch: int
    epochs_ran: int
    best_val_loss: float
    early_stopped: bool
    history: list[dict[str, float]]
    test_evaluation: EvaluationResult
    checkpoint_path: Path | None


class BaselineTrainer:
    """Trainer implementing the exact Chauhan et al. (2026) training protocol (Table 3 & App. B)."""

    def __init__(
        self,
        model: CIST_GNN,
        edge_index: torch.Tensor,
        scaler: TargetScaler,
        feature_names: Sequence[str],
        station_names: Sequence[str],
        learning_rate: float = 5e-4,
        weight_decay: float = 1e-5,
        max_epochs: int = 150,
        early_stopping_patience: int = 20,
        device: torch.device | str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.edge_index = edge_index.to(self.device)
        self.scaler = scaler
        self.feature_names = list(feature_names)
        self.station_names = list(station_names)

        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        self.max_epochs = max_epochs
        self.early_stopping_patience = early_stopping_patience

    def _run_epoch(self, loader: DataLoader, train: bool) -> tuple[float, float]:
        """Run one pass over loader. Returns (mean_mse, mean_mae) in normalized space."""
        self.model.train(mode=train)
        total_mse = 0.0
        total_mae = 0.0
        total_samples = 0

        context = torch.enable_grad() if train else torch.no_grad()
        with context:
            for x_batch, y_batch in loader:
                x_batch = x_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                if train:
                    self.optimizer.zero_grad()

                preds, _ = self.model(x_batch, self.edge_index)
                loss = self.criterion(preds, y_batch)

                if train:
                    loss.backward()
                    self.optimizer.step()

                batch_size = x_batch.shape[0]
                total_mse += float(loss.item()) * batch_size
                total_mae += float(torch.mean(torch.abs(preds.detach() - y_batch)).item()) * batch_size
                total_samples += batch_size

        denom = max(total_samples, 1)
        return total_mse / denom, total_mae / denom

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> EvaluationResult:
        """Evaluate model on a DataLoader and compute unscaled metrics + attention attributions."""
        self.model.eval()
        total_loss = 0.0
        total_samples = 0

        preds_norm_list: list[np.ndarray] = []
        targets_norm_list: list[np.ndarray] = []
        attn_sum: np.ndarray | None = None

        for x_batch, y_batch in loader:
            x_batch = x_batch.to(self.device)
            y_batch = y_batch.to(self.device)

            preds, attn_weights = self.model(x_batch, self.edge_index)
            loss = self.criterion(preds, y_batch)

            batch_size = x_batch.shape[0]
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            preds_norm_list.append(preds.cpu().numpy())
            targets_norm_list.append(y_batch.cpu().numpy())

            batch_attn_sum = attn_weights.sum(dim=0).cpu().numpy()
            attn_sum = batch_attn_sum if attn_sum is None else attn_sum + batch_attn_sum

        preds_norm = np.concatenate(preds_norm_list, axis=0)      # [M, N, 1]
        targets_norm = np.concatenate(targets_norm_list, axis=0)  # [M, N, 1]

        preds_unscaled = self.scaler.inverse_transform_target(preds_norm)[..., 0]    # [M, N]
        targets_unscaled = self.scaler.inverse_transform_target(targets_norm)[..., 0]  # [M, N]

        overall_metrics = compute_regression_metrics(targets_unscaled, preds_unscaled)
        per_station = compute_per_station_metrics(
            targets_unscaled, preds_unscaled, self.station_names
        )

        assert attn_sum is not None
        mean_attn_nlf = attn_sum / max(total_samples, 1)  # [N, L, F]
        global_attn_f = mean_attn_nlf.mean(axis=(0, 1))   # [F]
        station_attn_nf = mean_attn_nlf.mean(axis=1)      # [N, F]
        lag_attn_lf = mean_attn_nlf.mean(axis=0)          # [L, F]

        mean_feature_attention = {
            fname: float(global_attn_f[i]) for i, fname in enumerate(self.feature_names)
        }
        station_feature_attention = {
            sname: {
                fname: float(station_attn_nf[s_idx, f_idx])
                for f_idx, fname in enumerate(self.feature_names)
            }
            for s_idx, sname in enumerate(self.station_names)
        }
        lag_feature_attention = [
            {
                fname: float(lag_attn_lf[lag_idx, f_idx])
                for f_idx, fname in enumerate(self.feature_names)
            }
            for lag_idx in range(lag_attn_lf.shape[0])
        ]

        return EvaluationResult(
            loss=total_loss / max(total_samples, 1),
            overall_metrics=overall_metrics,
            per_station_metrics=per_station,
            mean_feature_attention=mean_feature_attention,
            station_feature_attention=station_feature_attention,
            lag_feature_attention=lag_feature_attention,
            y_true_unscaled=targets_unscaled,
            y_pred_unscaled=preds_unscaled,
        )

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader,
        output_dir: str | Path | None = None,
        run_metadata: dict[str, Any] | None = None,
        verbose: bool = True,
    ) -> TrainingResult:
        """Train up to max_epochs with early stopping on validation MSE loss, then evaluate test."""
        early_stopper = EarlyStopping(patience=self.early_stopping_patience)
        best_state = copy.deepcopy(self.model.state_dict())
        best_epoch = 0
        history: list[dict[str, float]] = []

        for epoch in range(1, self.max_epochs + 1):
            train_mse, train_mae = self._run_epoch(train_loader, train=True)
            val_mse, val_mae = self._run_epoch(val_loader, train=False)

            history.append(
                {
                    "epoch": float(epoch),
                    "train_loss": train_mse,
                    "val_loss": val_mse,
                    "train_rmse": float(np.sqrt(max(train_mse, 0.0))),
                    "val_rmse": float(np.sqrt(max(val_mse, 0.0))),
                    "train_mae": train_mae,
                    "val_mae": val_mae,
                }
            )

            is_best = early_stopper.step(val_mse)
            if is_best:
                best_epoch = epoch
                best_state = copy.deepcopy(self.model.state_dict())

            if verbose:
                marker = " *" if is_best else ""
                print(
                    f"Epoch {epoch:03d}/{self.max_epochs:03d} | "
                    f"train_mse={train_mse:.6f} | val_mse={val_mse:.6f}{marker}"
                )

            if early_stopper.should_stop:
                if verbose:
                    print(
                        f"Early stopping triggered at epoch {epoch} "
                        f"(best epoch={best_epoch}, best val_mse={early_stopper.best_loss:.6f})"
                    )
                break

        self.model.load_state_dict(best_state)
        test_eval = self.evaluate(test_loader)

        checkpoint_path: Path | None = None
        if output_dir is not None:
            out_path = Path(output_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            checkpoint_path = out_path / "best_model.pt"
            torch.save(
                {
                    "model_state_dict": best_state,
                    "best_epoch": best_epoch,
                    "best_val_loss": early_stopper.best_loss,
                    "scaler": self.scaler.to_dict(),
                    "feature_names": self.feature_names,
                    "station_names": self.station_names,
                },
                checkpoint_path,
            )

            with (out_path / "history.json").open("w", encoding="utf-8") as fh:
                json.dump(history, fh, indent=2)

            with (out_path / "test_metrics.json").open("w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "test_mse_norm": test_eval.loss,
                        "overall_unscaled": test_eval.overall_metrics,
                        "per_station_unscaled": test_eval.per_station_metrics,
                    },
                    fh,
                    indent=2,
                )

            with (out_path / "feature_attributions.json").open("w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "global_mean": test_eval.mean_feature_attention,
                        "per_station": test_eval.station_feature_attention,
                        "per_lag": test_eval.lag_feature_attention,
                    },
                    fh,
                    indent=2,
                )

            # Save unscaled test predictions for Figure 6 & interactive dashboard inspection
            np.savez_compressed(
                out_path / "test_predictions.npz",
                y_true=test_eval.y_true_unscaled.astype(np.float32),
                y_pred=test_eval.y_pred_unscaled.astype(np.float32),
                station_names=np.array(self.station_names),
                feature_names=np.array(self.feature_names),
            )

            metadata = dict(run_metadata or {})
            metadata.update(
                {
                    "best_epoch": best_epoch,
                    "epochs_ran": len(history),
                    "best_val_loss": float(early_stopper.best_loss),
                    "early_stopped": bool(early_stopper.should_stop),
                    "device": str(self.device),
                    "feature_names": self.feature_names,
                    "station_names": self.station_names,
                }
            )
            with (out_path / "run_metadata.json").open("w", encoding="utf-8") as fh:
                json.dump(metadata, fh, indent=2)

        return TrainingResult(
            best_epoch=best_epoch,
            epochs_ran=len(history),
            best_val_loss=early_stopper.best_loss,
            early_stopped=early_stopper.should_stop,
            history=history,
            test_evaluation=test_eval,
            checkpoint_path=checkpoint_path,
        )
