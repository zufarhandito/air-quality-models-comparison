"""BAB 3 Anti-Leakage Multi-Horizon Dataset & As-Of Join Pipeline for Yogyakarta Future Fusion.

Implements strictly:
  - Eq. (3.1) Causal As-Of Join for Open-Meteo (hourly) and BMKG (3-hourly adm4), plus S3 Oracle
  - Eq. (3.2) Cyclical sin/cos encoding for hour (P=24), day-of-week (P=7), month (P=12), wind_dir (360)
  - Sec. 3.4.1 Rules:
      1) Filter estimated=True / observed=False; keep explicit stale indicator feature
      2) Causal forward-fill ONLY for short input gaps (<= 3h) + binary mask channel; exclude > 3h gaps
      3) Validation & Test targets (PM2.5) are NEVER imputed
      4) Chronological 70/15/15 split with purge gap between partitions + Train-only Z-score scaling
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from cist_gnn.data.stations import JOGJA_STATIONS, get_jogja_station_names

WeatherProvider = Literal["open_meteo", "bmkg", "oracle"]

STATION_ID_ORDER: tuple[str, ...] = ("bmkg_sleman", "dteti_ugm", "amaranta_prambanan")

HIST_FEATURE_NAMES: tuple[str, ...] = (
    "PM2.5",
    "TEMP",
    "RH",
    "PRES",
    "WSPM",
    "WD_SIN",
    "WD_COS",
    "STALE_FLAG",
    "PM25_MASK",
    "WX_MASK",
)
# Indices of continuous historical features scaled with Train-only Z-score (exclude sin/cos & binary masks)
HIST_SCALE_INDICES: tuple[int, ...] = (0, 1, 2, 3, 4)

FUTURE_WEATHER_FEATURE_NAMES: tuple[str, ...] = (
    "fut_temp_target",
    "fut_rh_target",
    "fut_precip_target",
    "fut_rain_target",
    "fut_precip_prob_target",
    "fut_wspm_target",
    "fut_wd_sin_target",
    "fut_wd_cos_target",
    "fut_pres_target",
    "fut_cloud_target",
    "fut_temp_mean",
    "fut_rh_mean",
    "fut_wspm_mean",
    "fut_precip_sum",
    "fut_cloud_mean",
)
# Exclude sin/cos (indices 6, 7) from Z-score scaling
FUTURE_SCALE_INDICES: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, 14)

CALENDAR_FEATURE_NAMES: tuple[str, ...] = (
    "cal_hour_sin",
    "cal_hour_cos",
    "cal_dow_sin",
    "cal_dow_cos",
    "cal_month_sin",
    "cal_month_cos",
)


@dataclass
class FusionSampleBundle:
    """Array container for one chronological split (Train, Val, or Test)."""

    x_hist: np.ndarray              # [M, N, L, F_hist]
    w_future: np.ndarray            # [M, N, F_fut]
    c_calendar: np.ndarray          # [M, N, F_cal]
    y_target: np.ndarray            # [M, N, 1] (normalized)
    y_target_raw: np.ndarray        # [M, N] (unscaled observed PM2.5 ug/m^3)
    y_origin_raw: np.ndarray        # [M, N] (unscaled PM2.5 at origin t for persistence baseline)
    origin_timestamps_utc: np.ndarray   # [M] datetime64[ns]
    target_timestamps_utc: np.ndarray   # [M] datetime64[ns]
    forecast_issued_utc: np.ndarray     # [M] datetime64[ns] (latest issue time across stations <= origin_end)
    target_timestamps_wib: list[str]


class FeatureBlockScaler:
    """Train-only Z-score scaler applied strictly to selected continuous channel indices."""

    def __init__(self, scale_indices: tuple[int, ...], eps: float = 1e-8) -> None:
        self.scale_indices = scale_indices
        self.eps = eps
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def fit(self, arr: np.ndarray) -> FeatureBlockScaler:
        # arr has feature dim on axis -1
        flat = arr.reshape(-1, arr.shape[-1]).astype(np.float64)
        sub = flat[:, list(self.scale_indices)]
        mean = np.nanmean(sub, axis=0)
        std = np.nanstd(sub, axis=0)
        mean = np.where(np.isfinite(mean), mean, 0.0)
        std = np.where(np.isfinite(std) & (std >= self.eps), std, 1.0)
        self.mean = mean
        self.std = std
        return self

    def transform(self, arr: np.ndarray) -> np.ndarray:
        assert self.mean is not None and self.std is not None
        out = arr.astype(np.float64, copy=True)
        idx = list(self.scale_indices)
        out[..., idx] = (out[..., idx] - self.mean) / self.std
        return out.astype(np.float32)

    def inverse_transform_channel(self, norm_vals: np.ndarray, channel_pos: int = 0) -> np.ndarray:
        assert self.mean is not None and self.std is not None
        return (
            np.asarray(norm_vals, dtype=np.float64) * float(self.std[channel_pos])
            + float(self.mean[channel_pos])
        )

    def to_dict(self) -> dict[str, object]:
        assert self.mean is not None and self.std is not None
        return {
            "scale_indices": list(self.scale_indices),
            "eps": float(self.eps),
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> FeatureBlockScaler:
        indices = tuple(int(i) for i in payload["scale_indices"])  # type: ignore[arg-type]
        scaler = cls(scale_indices=indices, eps=float(payload.get("eps", 1e-8)))
        scaler.mean = np.asarray(payload["mean"], dtype=np.float64)
        scaler.std = np.asarray(payload["std"], dtype=np.float64)
        return scaler


@dataclass
class PreparedJogjaFusionData:
    """Complete anti-leakage Train / Val / Test splits for BAB 3 multi-horizon experiments."""

    train: FusionSampleBundle
    val: FusionSampleBundle
    test: FusionSampleBundle
    hist_scaler: FeatureBlockScaler
    future_scaler: FeatureBlockScaler
    horizon: int
    lookback_window: int
    weather_provider: WeatherProvider
    is_operational: bool
    gap_hours_used: int
    total_valid_samples: int
    station_names: list[str]
    hist_feature_names: list[str]
    future_feature_names: list[str]
    calendar_feature_names: list[str]
    time_range_wib: str
    audit_summary: dict[str, object]


class JogjaFusionTorchDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]):
    """PyTorch Dataset returning (x_hist, w_future, c_calendar, y_target)."""

    def __init__(self, bundle: FusionSampleBundle) -> None:
        self.x_hist = torch.from_numpy(bundle.x_hist.astype(np.float32))
        self.w_future = torch.from_numpy(bundle.w_future.astype(np.float32))
        self.c_calendar = torch.from_numpy(bundle.c_calendar.astype(np.float32))
        self.y_target = torch.from_numpy(bundle.y_target.astype(np.float32))

    def __len__(self) -> int:
        return int(self.x_hist.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.x_hist[idx], self.w_future[idx], self.c_calendar[idx], self.y_target[idx]


def _encode_cyclical(values: np.ndarray | float, period: float) -> tuple[np.ndarray, np.ndarray]:
    angles = 2.0 * np.pi * np.asarray(values, dtype=np.float64) / period
    return np.sin(angles), np.cos(angles)


def _calendar_features_for_timestamp(ts_utc: pd.Timestamp) -> np.ndarray:
    """Compute 6 cyclical calendar features at target time t+h in Asia/Jakarta (WIB) local time."""
    ts_wib = ts_utc.tz_convert("Asia/Jakarta")
    h_sin, h_cos = _encode_cyclical(ts_wib.hour, 24.0)
    d_sin, d_cos = _encode_cyclical(ts_wib.day_of_week, 7.0)
    m_sin, m_cos = _encode_cyclical(ts_wib.month - 1, 12.0)
    return np.array([h_sin, h_cos, d_sin, d_cos, m_sin, m_cos], dtype=np.float64)


def _resolve_station_csv(data_dir: Path, csv_filename: str) -> Path:
    """Resolve station CSV across both Drive/scrapped (`01_pm25_observed/*_new.csv`) and VPS (`*.csv`) layouts."""
    alt_filename = csv_filename.replace("_new.csv", ".csv")
    candidates = [
        data_dir / "01_pm25_observed" / csv_filename,
        data_dir / "01_pm25_observed" / alt_filename,
        data_dir / csv_filename,
        data_dir / alt_filename,
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    tried = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"Missing station CSV (tried: {tried})")


def _resolve_open_meteo_dir(data_dir: Path) -> Path:
    for cand in (
        data_dir / "02_weather_forecast" / "open_meteo",
        data_dir / "weather_forecast" / "open_meteo",
        data_dir / "open_meteo",
    ):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Open-Meteo folder not found under {data_dir.resolve()}")


def _resolve_bmkg_dir(data_dir: Path) -> Path:
    for cand in (
        data_dir / "02_weather_forecast" / "bmkg",
        data_dir / "weather_forecast" / "bmkg",
        data_dir / "bmkg",
    ):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"BMKG folder not found under {data_dir.resolve()}")


def _load_observed_hourly_grid(
    scrapped_dir: Path,
    max_causal_ffill_hours: int = 3,
) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    """Load 3 Yogyakarta IQAir CSVs with strict causal missing-data rules (§3.4.1).

    Supports both `data/scrapped/01_pm25_observed/*_new.csv` and VPS `/home/iqair/iqair-collector/data/*.csv`.

    Returns:
      - hourly_index (UTC DatetimeIndex)
      - hist_features [T, 3, F_hist] (causally forward-filled up to max_causal_ffill_hours)
      - raw_pm25_observed [T, 3] (UNIMPUTED ground truth targets; NaN if missing/estimated)
      - hist_valid_mask [T] bool (True if all 3 stations have finite historical inputs at step t)
      - quality_audit dict
    """
    frames: list[pd.DataFrame] = []
    starts: list[pd.Timestamp] = []
    ends: list[pd.Timestamp] = []
    stale_ratios: dict[str, float] = {}
    estimated_filtered: dict[str, int] = {}

    for st in JOGJA_STATIONS:
        csv_path = _resolve_station_csv(scrapped_dir, st.csv_filename)
        df = pd.read_csv(csv_path)
        df["ts"] = pd.to_datetime(df["interval_start_utc"], utc=True)

        # Rule 1: Filter estimated=True or observed=False
        est_mask = pd.to_numeric(df.get("estimated", 0), errors="coerce").fillna(0) != 0
        obs_mask = pd.to_numeric(df.get("observed", 1), errors="coerce").fillna(1) == 0
        bad_mask = est_mask | obs_mask
        estimated_filtered[st.name] = int(bad_mask.sum())
        df = df[~bad_mask].copy()

        df = df.sort_values("ts").drop_duplicates(subset=["ts"], keep="last").set_index("ts")
        stale_flag = df.get("quality_flags", pd.Series("", index=df.index)).astype(str).str.contains(
            "stale", case=False, na=False
        )
        stale_ratios[st.name] = float(stale_flag.mean()) if len(df) > 0 else 0.0

        mapped = pd.DataFrame(index=df.index)
        mapped["PM2.5"] = pd.to_numeric(df.get("pm25_ugm3"), errors="coerce")
        mapped["TEMP"] = pd.to_numeric(df.get("temperature_source"), errors="coerce")
        mapped["RH"] = pd.to_numeric(df.get("humidity_source"), errors="coerce")
        mapped["PRES"] = pd.to_numeric(df.get("pressure_source"), errors="coerce")
        mapped["WSPM"] = pd.to_numeric(df.get("wind_speed_source"), errors="coerce") / 3.6  # km/h -> m/s
        wd_deg = pd.to_numeric(df.get("wind_direction_source"), errors="coerce")
        wd_sin, wd_cos = _encode_cyclical(wd_deg.to_numpy(dtype=np.float64), 360.0)
        mapped["WD_SIN"] = wd_sin
        mapped["WD_COS"] = wd_cos
        mapped["STALE_FLAG"] = stale_flag.astype(np.float64)

        starts.append(df.index.min())
        ends.append(df.index.max())
        frames.append(mapped)

    common_start = max(starts)
    common_end = min(ends)
    hourly_index = pd.date_range(common_start, common_end, freq="h", tz="UTC")
    t_len = len(hourly_index)
    n_stations = len(JOGJA_STATIONS)

    hist_arr = np.full((t_len, n_stations, len(HIST_FEATURE_NAMES)), np.nan, dtype=np.float64)
    raw_pm25 = np.full((t_len, n_stations), np.nan, dtype=np.float64)

    for s_idx, fdf in enumerate(frames):
        re = fdf.reindex(hourly_index)
        raw_pm25[:, s_idx] = re["PM2.5"].to_numpy(dtype=np.float64)

        pm25_was_missing = re["PM2.5"].isna()
        wx_cols = ["TEMP", "RH", "PRES", "WSPM", "WD_SIN", "WD_COS"]
        wx_was_missing = re[wx_cols].isna().any(axis=1)

        # Rule 3: Strictly causal forward-fill ONLY for gaps <= max_causal_ffill_hours (default 3h)
        filled = re.ffill(limit=max_causal_ffill_hours)
        filled["STALE_FLAG"] = filled["STALE_FLAG"].fillna(0.0)

        pm25_mask = (pm25_was_missing & filled["PM2.5"].notna()).astype(np.float64)
        wx_mask = (wx_was_missing & filled[wx_cols].notna().all(axis=1)).astype(np.float64)

        filled["PM25_MASK"] = pm25_mask
        filled["WX_MASK"] = wx_mask
        hist_arr[:, s_idx, :] = filled[list(HIST_FEATURE_NAMES)].to_numpy(dtype=np.float64)

    hist_valid_mask = np.isfinite(hist_arr).all(axis=(1, 2))
    audit = {
        "aligned_hours": t_len,
        "valid_hist_hours": int(hist_valid_mask.sum()),
        "valid_unimputed_target_hours": int(np.isfinite(raw_pm25).all(axis=1).sum()),
        "estimated_rows_filtered": estimated_filtered,
        "stale_ratio_per_station": stale_ratios,
        "max_causal_ffill_hours": max_causal_ffill_hours,
    }
    return hourly_index, hist_arr, raw_pm25, hist_valid_mask, audit


def _load_open_meteo_index(scrapped_dir: Path) -> dict[str, dict[pd.Timestamp, pd.DataFrame]]:
    """Index Open-Meteo forecasts by station_id -> issue_hour_utc -> DataFrame indexed by valid_utc."""
    om_dir = _resolve_open_meteo_dir(scrapped_dir)
    files = sorted(om_dir.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No Open-Meteo CSVs found under {om_dir.resolve()}")

    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["issue_h"] = pd.to_datetime(df["issue_hour_utc"], utc=True)
    df["issued_at"] = pd.to_datetime(df["forecast_issued_at_utc"], utc=True)
    df["valid_t"] = pd.to_datetime(df["forecast_valid_utc"], utc=True)
    df = df.sort_values(["station_id", "issue_h", "issued_at", "valid_t"]).drop_duplicates(
        subset=["station_id", "issue_h", "valid_t"], keep="last"
    )

    index: dict[str, dict[pd.Timestamp, pd.DataFrame]] = {sid: {} for sid in STATION_ID_ORDER}
    for (sid, ih), grp in df.groupby(["station_id", "issue_h"]):
        if sid in index:
            index[sid][ih] = grp.set_index("valid_t").sort_index()
    return index


def _load_bmkg_table(scrapped_dir: Path) -> pd.DataFrame:
    bmkg_dir = _resolve_bmkg_dir(scrapped_dir)
    files = sorted(bmkg_dir.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No BMKG CSVs found under {bmkg_dir.resolve()}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["analysis_t"] = pd.to_datetime(df["analysis_date_utc"], utc=True)
    df["first_seen_t"] = pd.to_datetime(df["first_seen_at_utc"], utc=True)
    df["valid_t"] = pd.to_datetime(df["forecast_valid_utc"], utc=True)
    return df.sort_values(["station_id", "analysis_t", "first_seen_t", "valid_t"])


def _extract_open_meteo_future_vector(
    om_index: dict[str, dict[pd.Timestamp, pd.DataFrame]],
    origin_t: pd.Timestamp,
    horizon: int,
    max_vintage_age_hours: int = 6,
) -> tuple[np.ndarray, pd.Timestamp] | None:
    """Strict as-of join (Eq. 3.1) for Open-Meteo: pick latest issue_hour_utc <= origin_t."""
    target_t = origin_t + pd.Timedelta(hours=horizon)
    traj_times = pd.date_range(origin_t + pd.Timedelta(hours=1), target_t, freq="h", tz="UTC")

    out = np.zeros((len(STATION_ID_ORDER), len(FUTURE_WEATHER_FEATURE_NAMES)), dtype=np.float64)
    latest_issued_at: pd.Timestamp | None = None

    for s_idx, sid in enumerate(STATION_ID_ORDER):
        st_vintages = om_index.get(sid, {})
        # Find latest available issue_hour <= origin_t within max_vintage_age_hours
        chosen_ih: pd.Timestamp | None = None
        for lag in range(0, max_vintage_age_hours + 1):
            cand = origin_t - pd.Timedelta(hours=lag)
            if cand in st_vintages:
                chosen_ih = cand
                break
        if chosen_ih is None:
            return None

        vdf = st_vintages[chosen_ih]
        if target_t not in vdf.index:
            return None

        row_t = vdf.loc[target_t]
        traj = vdf.reindex(traj_times)
        if traj["temperature_2m_c"].isna().all():
            return None

        issued_ts = pd.Timestamp(row_t["issued_at"])
        # Operational audit: issue_hour <= origin_t strictly
        if chosen_ih > origin_t:
            raise AssertionError(f"As-of join violation: issue_hour {chosen_ih} > origin {origin_t}")
        if latest_issued_at is None or issued_ts > latest_issued_at:
            latest_issued_at = issued_ts

        wd_sin, wd_cos = _encode_cyclical(float(row_t["wind_direction_10m_deg"]), 360.0)
        out[s_idx] = np.array(
            [
                float(row_t["temperature_2m_c"]),
                float(row_t["relative_humidity_2m_pct"]),
                float(row_t["precipitation_mm"]),
                float(row_t["rain_mm"]),
                float(row_t["precipitation_probability_pct"]),
                float(row_t["wind_speed_10m_ms"]),
                float(wd_sin),
                float(wd_cos),
                float(row_t["surface_pressure_hpa"]),
                float(row_t["cloud_cover_pct"]),
                float(traj["temperature_2m_c"].mean()),
                float(traj["relative_humidity_2m_pct"].mean()),
                float(traj["wind_speed_10m_ms"].mean()),
                float(traj["precipitation_mm"].sum()),
                float(traj["cloud_cover_pct"].mean()),
            ],
            dtype=np.float64,
        )

    assert latest_issued_at is not None
    return out, latest_issued_at


def _extract_bmkg_future_vector(
    bmkg_df: pd.DataFrame,
    origin_t: pd.Timestamp,
    horizon: int,
) -> tuple[np.ndarray, pd.Timestamp] | None:
    """Strict as-of join (Eq. 3.1) for BMKG 3-hourly adm4: analysis_date <= t & first_seen <= t+1h."""
    target_t = origin_t + pd.Timedelta(hours=horizon)
    origin_cutoff = origin_t + pd.Timedelta(minutes=59)
    out = np.zeros((len(STATION_ID_ORDER), len(FUTURE_WEATHER_FEATURE_NAMES)), dtype=np.float64)
    latest_issued_at: pd.Timestamp | None = None

    for s_idx, sid in enumerate(STATION_ID_ORDER):
        sub = bmkg_df[
            (bmkg_df["station_id"] == sid)
            & (bmkg_df["analysis_t"] <= origin_t)
            & (bmkg_df["first_seen_t"] <= origin_cutoff)
        ]
        if sub.empty:
            return None

        # Pick most recent analysis_date_utc available as-of origin_t
        latest_analysis = sub["analysis_t"].max()
        vintage = sub[sub["analysis_t"] == latest_analysis].sort_values("valid_t")
        if vintage.empty:
            return None

        # Nearest 3-hourly valid timestamp within +-3h of target_t
        diffs = (vintage["valid_t"] - target_t).abs()
        best_pos = int(diffs.argmin())
        if diffs.iloc[best_pos] > pd.Timedelta(hours=3):
            return None

        row_t = vintage.iloc[best_pos]
        traj = vintage[
            (vintage["valid_t"] >= origin_t) & (vintage["valid_t"] <= target_t + pd.Timedelta(hours=2))
        ]
        if traj.empty:
            traj = vintage.iloc[best_pos : best_pos + 1]

        issued_ts = pd.Timestamp(row_t["first_seen_t"])
        if latest_issued_at is None or issued_ts > latest_issued_at:
            latest_issued_at = issued_ts

        wd_sin, wd_cos = _encode_cyclical(float(row_t["wind_direction_deg"]), 360.0)
        temp_t = float(row_t["temperature_c"])
        rh_t = float(row_t["relative_humidity_pct"])
        precip_t = float(row_t["precipitation_mm"])
        ws_t = float(row_t["wind_speed_ms"])
        cloud_t = float(row_t["cloud_cover_pct"])

        out[s_idx] = np.array(
            [
                temp_t,
                rh_t,
                precip_t,
                precip_t,  # rain proxy
                100.0 if precip_t > 0.0 else 0.0,
                ws_t,
                float(wd_sin),
                float(wd_cos),
                1012.0,  # constant neutral pressure (not in BMKG adm4 API)
                cloud_t,
                float(traj["temperature_c"].mean()),
                float(traj["relative_humidity_pct"].mean()),
                float(traj["wind_speed_ms"].mean()),
                float(traj["precipitation_mm"].sum()),
                float(traj["cloud_cover_pct"].mean()),
            ],
            dtype=np.float64,
        )

    assert latest_issued_at is not None
    return out, latest_issued_at


def _extract_oracle_future_vector(
    hourly_index: pd.DatetimeIndex,
    hist_arr: np.ndarray,
    om_index: dict[str, dict[pd.Timestamp, pd.DataFrame]],
    origin_idx: int,
    horizon: int,
) -> tuple[np.ndarray, pd.Timestamp] | None:
    """S3 Non-Operational Oracle upper-bound: uses actual future weather observed at t+1..t+h."""
    target_idx = origin_idx + horizon
    if target_idx >= len(hourly_index):
        return None
    traj_slice = hist_arr[origin_idx + 1 : target_idx + 1]  # [h, N, F_hist]
    if not np.isfinite(traj_slice[:, :, 1:7]).all():
        return None

    target_t = hourly_index[target_idx]
    out = np.zeros((len(STATION_ID_ORDER), len(FUTURE_WEATHER_FEATURE_NAMES)), dtype=np.float64)

    for s_idx, sid in enumerate(STATION_ID_ORDER):
        # Actual IQAir weather at target_idx: TEMP=1, RH=2, PRES=3, WSPM=4, WD_SIN=5, WD_COS=6
        temp_t = float(hist_arr[target_idx, s_idx, 1])
        rh_t = float(hist_arr[target_idx, s_idx, 2])
        pres_t = float(hist_arr[target_idx, s_idx, 3])
        ws_t = float(hist_arr[target_idx, s_idx, 4])
        wd_sin = float(hist_arr[target_idx, s_idx, 5])
        wd_cos = float(hist_arr[target_idx, s_idx, 6])

        # Augment precip/cloud with lead_time=0 analysis if present at target_t
        precip_t, rain_t, prob_t, cloud_t = 0.0, 0.0, 0.0, 50.0
        st_v = om_index.get(sid, {})
        if target_t in st_v and target_t in st_v[target_t].index:
            now_row = st_v[target_t].loc[target_t]
            precip_t = float(now_row["precipitation_mm"])
            rain_t = float(now_row["rain_mm"])
            prob_t = float(now_row["precipitation_probability_pct"])
            cloud_t = float(now_row["cloud_cover_pct"])

        out[s_idx] = np.array(
            [
                temp_t,
                rh_t,
                precip_t,
                rain_t,
                prob_t,
                ws_t,
                wd_sin,
                wd_cos,
                pres_t,
                cloud_t,
                float(traj_slice[:, s_idx, 1].mean()),
                float(traj_slice[:, s_idx, 2].mean()),
                float(traj_slice[:, s_idx, 4].mean()),
                precip_t * horizon,
                cloud_t,
            ],
            dtype=np.float64,
        )
    return out, target_t


def prepare_jogja_fusion_data(
    scrapped_dir: str | Path = "data/scrapped",
    horizon: int = 1,
    lookback_window: int = 12,
    weather_provider: WeatherProvider = "open_meteo",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    max_causal_ffill_hours: int = 3,
    enforce_gap: bool = True,
) -> PreparedJogjaFusionData:
    """Build strictly chronological, leakage-free Train/Val/Test bundles for BAB 3 experiments."""
    base = Path(scrapped_dir)
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")
    if horizon < 1 or lookback_window < 1:
        raise ValueError("horizon and lookback_window must be >= 1")

    hourly_index, hist_arr, raw_pm25, hist_valid_mask, obs_audit = _load_observed_hourly_grid(
        base, max_causal_ffill_hours=max_causal_ffill_hours
    )

    om_index = _load_open_meteo_index(base) if weather_provider in ("open_meteo", "oracle") else {}
    bmkg_df = _load_bmkg_table(base) if weather_provider == "bmkg" else pd.DataFrame()

    x_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    c_list: list[np.ndarray] = []
    y_raw_list: list[np.ndarray] = []
    y_orig_list: list[np.ndarray] = []
    origin_ts_list: list[np.datetime64] = []
    target_ts_list: list[np.datetime64] = []
    issued_ts_list: list[np.datetime64] = []
    target_wib_list: list[str] = []

    t_len = len(hourly_index)
    for origin_idx in range(lookback_window - 1, t_len - horizon):
        start_idx = origin_idx - lookback_window + 1
        target_idx = origin_idx + horizon

        # Rule 3: Exclude any window containing a historical gap > max_causal_ffill_hours
        if not hist_valid_mask[start_idx : origin_idx + 1].all():
            continue
        # Rule 4: Target PM2.5 at t+h must be strictly UNIMPUTED observed ground truth across all 3 stations
        if not np.isfinite(raw_pm25[target_idx]).all():
            continue

        origin_t = hourly_index[origin_idx]
        target_t = hourly_index[target_idx]

        if weather_provider == "open_meteo":
            fut = _extract_open_meteo_future_vector(om_index, origin_t, horizon)
        elif weather_provider == "bmkg":
            fut = _extract_bmkg_future_vector(bmkg_df, origin_t, horizon)
        elif weather_provider == "oracle":
            fut = _extract_oracle_future_vector(hourly_index, hist_arr, om_index, origin_idx, horizon)
        else:
            raise ValueError(f"Unsupported weather_provider: {weather_provider!r}")

        if fut is None:
            continue
        w_vec, issued_t = fut
        if not np.isfinite(w_vec).all():
            continue

        # [L, N, F_hist] -> [N, L, F_hist]
        x_win = np.transpose(hist_arr[start_idx : origin_idx + 1], (1, 0, 2)).copy()
        cal_vec = np.broadcast_to(
            _calendar_features_for_timestamp(target_t)[None, :], (len(JOGJA_STATIONS), len(CALENDAR_FEATURE_NAMES))
        ).copy()

        x_list.append(x_win)
        w_list.append(w_vec)
        c_list.append(cal_vec)
        y_raw_list.append(raw_pm25[target_idx].copy())
        y_orig_list.append(hist_arr[origin_idx, :, 0].copy())
        origin_ts_list.append(origin_t.tz_convert(None).to_datetime64())
        target_ts_list.append(target_t.tz_convert(None).to_datetime64())
        issued_ts_list.append(issued_t.tz_convert(None).to_datetime64())
        target_wib_list.append(target_t.tz_convert("Asia/Jakarta").strftime("%Y-%m-%d %H:%M WIB"))

    total_m = len(x_list)
    if total_m < 12:
        raise ValueError(
            f"Too few valid aligned samples ({total_m}) for horizon={horizon}h, lookback={lookback_window}h, "
            f"provider={weather_provider!r}. Collect more scraped hours in {base.resolve()}."
        )

    x_all = np.stack(x_list, axis=0)         # [M, N, L, F_hist]
    w_all = np.stack(w_list, axis=0)         # [M, N, F_fut]
    c_all = np.stack(c_list, axis=0)         # [M, N, F_cal]
    y_raw_all = np.stack(y_raw_list, axis=0) # [M, N]
    y_orig_all = np.stack(y_orig_list, axis=0)
    origin_ts_all = np.asarray(origin_ts_list)
    target_ts_all = np.asarray(target_ts_list)
    issued_ts_all = np.asarray(issued_ts_list)

    # Chronological 70 / 15 / 15 split with anti-leakage purge gap between partitions
    gap = horizon if enforce_gap else 0
    # Ensure at least 3 samples in val and test on short pilot snapshots
    max_feasible_gap = max(0, (total_m - 12) // 4)
    gap_used = min(gap, max_feasible_gap)

    usable = total_m - 2 * gap_used
    n_train = max(6, int(round(usable * train_ratio)))
    n_val = max(3, int(round(usable * val_ratio)))
    n_test = usable - n_train - n_val
    if n_test < 3:
        n_test = 3
        n_train = max(6, usable - n_val - n_test)

    tr_sl = slice(0, n_train)
    va_sl = slice(n_train + gap_used, n_train + gap_used + n_val)
    te_sl = slice(n_train + gap_used + n_val + gap_used, total_m)

    # Fit scalers STRICTLY on Training split only
    hist_scaler = FeatureBlockScaler(HIST_SCALE_INDICES).fit(x_all[tr_sl])
    future_scaler = FeatureBlockScaler(FUTURE_SCALE_INDICES).fit(w_all[tr_sl])

    pm25_mean = float(hist_scaler.mean[0])  # type: ignore[index]
    pm25_std = float(hist_scaler.std[0])    # type: ignore[index]

    def _make_bundle(sl: slice) -> FusionSampleBundle:
        x_norm = hist_scaler.transform(x_all[sl])
        w_norm = future_scaler.transform(w_all[sl])
        y_raw = y_raw_all[sl]
        y_norm = ((y_raw - pm25_mean) / pm25_std)[..., None].astype(np.float32)
        return FusionSampleBundle(
            x_hist=x_norm,
            w_future=w_norm,
            c_calendar=c_all[sl].astype(np.float32),
            y_target=y_norm,
            y_target_raw=y_raw.astype(np.float64),
            y_origin_raw=y_orig_all[sl].astype(np.float64),
            origin_timestamps_utc=origin_ts_all[sl],
            target_timestamps_utc=target_ts_all[sl],
            forecast_issued_utc=issued_ts_all[sl],
            target_timestamps_wib=target_wib_list[sl],
        )

    train_b = _make_bundle(tr_sl)
    val_b = _make_bundle(va_sl)
    test_b = _make_bundle(te_sl)

    # Strict anti-leakage assertions
    assert train_b.origin_timestamps_utc[-1] < val_b.origin_timestamps_utc[0], "Train/Val temporal overlap!"
    assert val_b.origin_timestamps_utc[-1] < test_b.origin_timestamps_utc[0], "Val/Test temporal overlap!"
    assert np.all(train_b.target_timestamps_utc > train_b.origin_timestamps_utc)
    assert np.all(test_b.target_timestamps_utc > test_b.origin_timestamps_utc)
    if weather_provider != "oracle":
        # Open-Meteo is fetched at minute :02 of issue_hour <= origin_t; BMKG within origin_t + 59m
        tol = np.timedelta64(59, "m")
        for split_name, b in (("train", train_b), ("val", val_b), ("test", test_b)):
            if not np.all(b.forecast_issued_utc <= b.origin_timestamps_utc + tol):
                raise AssertionError(f"Forecast vintage leakage detected in {split_name} split!")

    audit_summary: dict[str, object] = {
        **obs_audit,
        "total_valid_samples": total_m,
        "train_samples": len(train_b.y_target_raw),
        "val_samples": len(val_b.y_target_raw),
        "test_samples": len(test_b.y_target_raw),
        "gap_hours_requested": gap,
        "gap_hours_used": gap_used,
        "pilot_short_dataset_notice": total_m < 300,
        "weather_provider": weather_provider,
        "is_operational": weather_provider != "oracle",
        "zero_test_target_imputation_verified": True,
        "as_of_join_verified": weather_provider != "oracle",
    }

    return PreparedJogjaFusionData(
        train=train_b,
        val=val_b,
        test=test_b,
        hist_scaler=hist_scaler,
        future_scaler=future_scaler,
        horizon=horizon,
        lookback_window=lookback_window,
        weather_provider=weather_provider,
        is_operational=weather_provider != "oracle",
        gap_hours_used=gap_used,
        total_valid_samples=total_m,
        station_names=get_jogja_station_names(),
        hist_feature_names=list(HIST_FEATURE_NAMES),
        future_feature_names=list(FUTURE_WEATHER_FEATURE_NAMES),
        calendar_feature_names=list(CALENDAR_FEATURE_NAMES),
        time_range_wib=f"{target_wib_list[0]} -> {target_wib_list[-1]}",
        audit_summary=audit_summary,
    )


def create_jogja_fusion_dataloaders(
    data: PreparedJogjaFusionData,
    batch_size: int = 32,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    return (
        DataLoader(JogjaFusionTorchDataset(data.train), batch_size=batch_size, shuffle=True),
        DataLoader(JogjaFusionTorchDataset(data.val), batch_size=batch_size, shuffle=False),
        DataLoader(JogjaFusionTorchDataset(data.test), batch_size=batch_size, shuffle=False),
    )


@dataclass
class LiveJogjaFusionInputs:
    """Latest real-time inference window for Yogyakarta operational forecasting."""

    origin_utc: pd.Timestamp
    origin_wib: str
    x_hist_raw: np.ndarray                         # [N, L, F_hist]
    current_pm25: np.ndarray                       # [N] latest PM2.5 at origin
    current_weather: dict[str, dict[str, float]]   # per-station TEMP, RH, PRES, WSPM, STALE_FLAG
    recent_timestamps_utc: list[str]
    recent_timestamps_wib: list[str]
    recent_pm25_raw: np.ndarray                    # [H_rec, N] (NaN where raw missing)
    recent_pm25_filled: np.ndarray                 # [H_rec, N] (causally filled)
    future_by_horizon: dict[int, dict[str, object]]  # h -> {w_future_raw [N,15], c_calendar [N,6], target_utc, target_wib, issued_utc, issued_wib}
    station_names: list[str]
    audit: dict[str, object]


def prepare_jogja_live_inputs(
    data_dir: str | Path,
    horizons: list[int],
    lookback_window: int = 12,
    weather_provider: WeatherProvider = "open_meteo",
    max_causal_ffill_hours: int = 3,
    history_hours: int = 24,
    max_vintage_age_hours: int = 12,
) -> LiveJogjaFusionInputs:
    """Build the latest causally valid live inference window from scraped VPS/local CSVs."""
    base = Path(data_dir)
    hourly_index, hist_arr, raw_pm25, hist_valid_mask, obs_audit = _load_observed_hourly_grid(
        base, max_causal_ffill_hours=max_causal_ffill_hours
    )

    if weather_provider == "open_meteo":
        om_index = _load_open_meteo_index(base)
        bmkg_df = pd.DataFrame()
    elif weather_provider == "bmkg":
        om_index = {}
        bmkg_df = _load_bmkg_table(base)
    else:
        raise ValueError("Live operational inference only supports 'open_meteo' or 'bmkg'.")

    # Find latest origin_idx where the entire lookback window [origin-L+1 .. origin] is finite
    t_len = len(hourly_index)
    chosen_origin: int | None = None
    for idx in range(t_len - 1, lookback_window - 2, -1):
        start_idx = idx - lookback_window + 1
        if hist_valid_mask[start_idx : idx + 1].all():
            chosen_origin = idx
            break
    if chosen_origin is None:
        raise ValueError(
            f"No complete {lookback_window}-hour observation window found in {base.resolve()}."
        )

    origin_t = hourly_index[chosen_origin]
    start_idx = chosen_origin - lookback_window + 1
    x_hist_raw = np.transpose(hist_arr[start_idx : chosen_origin + 1], (1, 0, 2)).copy()  # [N, L, F_hist]

    station_names = get_jogja_station_names()
    current_pm25 = hist_arr[chosen_origin, :, 0].copy()
    current_weather: dict[str, dict[str, float]] = {}
    for s_idx, sname in enumerate(station_names):
        current_weather[sname] = {
            "pm25": float(hist_arr[chosen_origin, s_idx, 0]),
            "temp_c": float(hist_arr[chosen_origin, s_idx, 1]),
            "rh_pct": float(hist_arr[chosen_origin, s_idx, 2]),
            "pres_hpa": float(hist_arr[chosen_origin, s_idx, 3]),
            "wspm_ms": float(hist_arr[chosen_origin, s_idx, 4]),
            "stale_flag": float(hist_arr[chosen_origin, s_idx, 7]),
            "pm25_imputed": float(hist_arr[chosen_origin, s_idx, 8]),
        }

    rec_start = max(0, chosen_origin - history_hours + 1)
    rec_slice = slice(rec_start, chosen_origin + 1)
    rec_ts = hourly_index[rec_slice]
    recent_timestamps_utc = [ts.isoformat() for ts in rec_ts]
    recent_timestamps_wib = [ts.tz_convert("Asia/Jakarta").strftime("%Y-%m-%d %H:%M WIB") for ts in rec_ts]

    future_by_horizon: dict[int, dict[str, object]] = {}
    for h in sorted(set(int(x) for x in horizons)):
        target_t = origin_t + pd.Timedelta(hours=h)
        if weather_provider == "open_meteo":
            fut = _extract_open_meteo_future_vector(
                om_index, origin_t, h, max_vintage_age_hours=max_vintage_age_hours
            )
        else:
            fut = _extract_bmkg_future_vector(bmkg_df, origin_t, h)
        if fut is None:
            continue
        w_vec, issued_t = fut
        if not np.isfinite(w_vec).all():
            continue

        cal_vec = np.broadcast_to(
            _calendar_features_for_timestamp(target_t)[None, :],
            (len(JOGJA_STATIONS), len(CALENDAR_FEATURE_NAMES)),
        ).copy()
        future_by_horizon[h] = {
            "w_future_raw": w_vec,
            "c_calendar": cal_vec,
            "target_utc": target_t.isoformat(),
            "target_wib": target_t.tz_convert("Asia/Jakarta").strftime("%Y-%m-%d %H:%M WIB"),
            "issued_utc": issued_t.isoformat(),
            "issued_wib": issued_t.tz_convert("Asia/Jakarta").strftime("%Y-%m-%d %H:%M WIB"),
        }

    if not future_by_horizon:
        raise ValueError(
            f"No valid future weather forecasts found as-of {origin_t} for horizons={horizons} "
            f"using provider={weather_provider!r}."
        )

    return LiveJogjaFusionInputs(
        origin_utc=origin_t,
        origin_wib=origin_t.tz_convert("Asia/Jakarta").strftime("%Y-%m-%d %H:%M WIB"),
        x_hist_raw=x_hist_raw,
        current_pm25=current_pm25,
        current_weather=current_weather,
        recent_timestamps_utc=recent_timestamps_utc,
        recent_timestamps_wib=recent_timestamps_wib,
        recent_pm25_raw=raw_pm25[rec_slice].copy(),
        recent_pm25_filled=hist_arr[rec_slice, :, 0].copy(),
        future_by_horizon=future_by_horizon,
        station_names=station_names,
        audit={
            **obs_audit,
            "latest_aligned_utc": hourly_index[-1].isoformat(),
            "chosen_origin_utc": origin_t.isoformat(),
            "origin_lag_hours_from_latest": int((t_len - 1) - chosen_origin),
        },
    )
