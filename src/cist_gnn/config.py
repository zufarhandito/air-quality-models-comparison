"""Configuration dataclasses and YAML loader for CIST-GNN (Chauhan et al., 2026)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml

HumidityFeature = Literal["RH", "DEWP", "PRES"]
ScalerType = Literal["standard", "minmax"]
ImputationMethod = Literal["linear_bidirectional", "causal_ffill"]
FeatureAttentionActivation = Literal["softmax", "sigmoid"]
PredictionHeadType = Literal["linear", "mlp"]
ModelVariant = Literal["full", "without_gat", "without_gru", "without_feature_attention"]


@dataclass
class DataConfig:
    data_dir: str = "data/beijing"
    lookback_window: int = 12
    forecast_horizon: int = 1
    humidity_feature: HumidityFeature = "RH"
    scaler_type: ScalerType = "standard"
    imputation_method: ImputationMethod = "linear_bidirectional"
    train_ratio: float = 0.70
    val_ratio: float = 0.10
    test_ratio: float = 0.20
    num_workers: int = 0

    def validate(self) -> None:
        if self.humidity_feature not in ("RH", "DEWP", "PRES"):
            raise ValueError(
                f"humidity_feature must be one of 'RH', 'DEWP', 'PRES'; got {self.humidity_feature!r}"
            )
        if self.scaler_type not in ("standard", "minmax"):
            raise ValueError(
                f"scaler_type must be 'standard' or 'minmax'; got {self.scaler_type!r}"
            )
        if self.imputation_method not in ("linear_bidirectional", "causal_ffill"):
            raise ValueError(
                f"imputation_method must be 'linear_bidirectional' or 'causal_ffill'; "
                f"got {self.imputation_method!r}"
            )
        ratio_sum = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(ratio_sum - 1.0) > 1e-6:
            raise ValueError(
                f"Split ratios must sum to 1.0, got {ratio_sum:.6f} "
                f"({self.train_ratio}, {self.val_ratio}, {self.test_ratio})"
            )
        if self.lookback_window < 1:
            raise ValueError("lookback_window must be >= 1")
        if self.forecast_horizon < 1:
            raise ValueError("forecast_horizon must be >= 1")


@dataclass
class GraphConfig:
    distance_threshold_km: float = 30.0
    add_self_loops: bool = True


@dataclass
class ModelConfig:
    num_features: int = 9
    hidden_dim: int = 128
    gru_units: int = 128
    gat_heads: int = 4
    gat_dropout: float = 0.2
    feature_attention_activation: FeatureAttentionActivation = "softmax"
    prediction_head_type: PredictionHeadType = "linear"
    variant: ModelVariant = "full"

    def validate(self) -> None:
        if self.feature_attention_activation not in ("softmax", "sigmoid"):
            raise ValueError(
                f"feature_attention_activation must be 'softmax' or 'sigmoid'; "
                f"got {self.feature_attention_activation!r}"
            )
        if self.prediction_head_type not in ("linear", "mlp"):
            raise ValueError(
                f"prediction_head_type must be 'linear' or 'mlp'; got {self.prediction_head_type!r}"
            )
        if self.variant not in ("full", "without_gat", "without_gru", "without_feature_attention"):
            raise ValueError(f"Unknown model variant: {self.variant!r}")


@dataclass
class TrainingConfig:
    batch_size: int = 32
    learning_rate: float = 5e-4
    weight_decay: float = 1e-5
    max_epochs: int = 150
    early_stopping_patience: int = 20
    output_dir: str = "outputs/beijing_baseline"
    device: str = "auto"


@dataclass
class ExperimentConfig:
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def validate(self) -> None:
        self.data.validate()
        self.model.validate()

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        with Path(path).open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}

        cfg = cls(
            seed=raw.get("seed", 42),
            data=DataConfig(**raw.get("data", {})),
            graph=GraphConfig(**raw.get("graph", {})),
            model=ModelConfig(**raw.get("model", {})),
            training=TrainingConfig(**raw.get("training", {})),
        )
        cfg.validate()
        return cfg
