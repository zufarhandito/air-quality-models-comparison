"""Data loading, station metadata, preprocessing, and dataset utilities for CIST-GNN."""

from cist_gnn.data.dataset import (
    SlidingWindowSpatioTemporalDataset,
    create_dataloaders,
    generate_synthetic_beijing_data,
)
from cist_gnn.data.download import UCI_BEIJING_ZIP_URL, download_beijing_dataset
from cist_gnn.data.preprocessing import (
    PreparedSplits,
    TargetScaler,
    TrainOnlyMinMaxScaler,
    TrainOnlyStandardScaler,
    chronological_split,
    compute_relative_humidity,
    get_feature_names,
    impute_causal,
    impute_linear_bidirectional,
    prepare_beijing_splits,
    prepare_splits_from_array,
)
from cist_gnn.data.jogja import (
    JOGJA_OBSERVED_FEATURES,
    JOGJA_UNOBSERVED_FEATURES,
    JogjaRawDataset,
    load_jogja_raw_tensor,
    prepare_jogja_for_zeroshot,
    prepare_jogja_splits,
    scaler_from_checkpoint_dict,
)
from cist_gnn.data.stations import (
    BEIJING_STATIONS,
    JOGJA_STATIONS,
    StationInfo,
    get_beijing_coordinates,
    get_beijing_station_names,
    get_jogja_coordinates,
    get_jogja_station_names,
)

__all__ = [
    "BEIJING_STATIONS",
    "JOGJA_OBSERVED_FEATURES",
    "JOGJA_STATIONS",
    "JOGJA_UNOBSERVED_FEATURES",
    "JogjaRawDataset",
    "PreparedSplits",
    "SlidingWindowSpatioTemporalDataset",
    "StationInfo",
    "TargetScaler",
    "TrainOnlyMinMaxScaler",
    "TrainOnlyStandardScaler",
    "UCI_BEIJING_ZIP_URL",
    "chronological_split",
    "compute_relative_humidity",
    "create_dataloaders",
    "download_beijing_dataset",
    "generate_synthetic_beijing_data",
    "get_beijing_coordinates",
    "get_beijing_station_names",
    "get_jogja_coordinates",
    "get_jogja_station_names",
    "get_feature_names",
    "impute_causal",
    "impute_linear_bidirectional",
    "load_jogja_raw_tensor",
    "prepare_beijing_splits",
    "prepare_jogja_for_zeroshot",
    "prepare_jogja_splits",
    "prepare_splits_from_array",
    "scaler_from_checkpoint_dict",
]
