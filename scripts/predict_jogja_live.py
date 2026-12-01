"""Operational Live PM2.5 Forecaster for Yogyakarta using trained BAB 3 CIST-GNN checkpoints.

Designed for lightweight hourly cron execution on CPU VPS (runs in < 2s and exits):
    python scripts/predict_jogja_live.py \
        --data-dir /home/iqair/iqair-collector/data \
        --checkpoint-dir outputs/jogja_fusion_open_meteo/checkpoints \
        --output-dir outputs/live_jogja
"""

from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cist_gnn.data.jogja_fusion import (
    FeatureBlockScaler,
    _load_observed_hourly_grid,
    prepare_jogja_live_inputs,
)
from cist_gnn.models.thesis_models import build_bab3_model


def pm25_category_id(pm25: float) -> dict[str, str]:
    """Map PM2.5 concentration (ug/m^3) to US-EPA / BMKG-aligned status label and hex color."""
    if pm25 <= 12.0:
        return {"label": "Baik", "level": "good", "color": "#2ecc71"}
    if pm25 <= 35.4:
        return {"label": "Sedang", "level": "moderate", "color": "#f1c40f"}
    if pm25 <= 55.4:
        return {"label": "Tidak Sehat (Sensitif)", "level": "usg", "color": "#e67e22"}
    if pm25 <= 150.4:
        return {"label": "Tidak Sehat", "level": "unhealthy", "color": "#e74c3c"}
    if pm25 <= 250.4:
        return {"label": "Sangat Tidak Sehat", "level": "very_unhealthy", "color": "#8e44ad"}
    return {"label": "Berbahaya", "level": "hazardous", "color": "#7f1d1d"}


def discover_checkpoints(checkpoint_dir: Path, model_key: str) -> dict[int, Path]:
    """Find saved `<model_key>_h<H>.pt` checkpoints sorted by horizon."""
    pattern = re.compile(rf"^{re.escape(model_key)}_h(\d+)\.pt$")
    found: dict[int, Path] = {}
    if not checkpoint_dir.exists():
        return found
    for fpath in checkpoint_dir.iterdir():
        if not fpath.is_file():
            continue
        m = pattern.match(fpath.name)
        if m:
            found[int(m.group(1))] = fpath
    return dict(sorted(found.items()))


def _load_existing_history(history_path: Path) -> list[dict]:
    if not history_path.exists():
        return []
    rows: list[dict] = []
    for line in history_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _append_history_if_new(history_path: Path, record: dict) -> list[dict]:
    rows = _load_existing_history(history_path)
    key = (record.get("origin_utc"), record.get("model_key"))
    exists = any((r.get("origin_utc"), r.get("model_key")) == key for r in rows)
    if not exists:
        history_path.parent.mkdir(parents=True, exist_ok=True)
        with history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        rows.append(record)
    return rows


def _verify_history_against_observations(
    history_rows: list[dict],
    data_dir: Path,
    station_names: list[str],
    max_rows: int = 120,
) -> list[dict]:
    """Match past logged live forecasts against newly arrived raw observed PM2.5."""
    if not history_rows:
        return []
    hourly_index, _, raw_pm25, _, _ = _load_observed_hourly_grid(data_dir, max_causal_ffill_hours=3)
    obs_map: dict[str, np.ndarray] = {}
    for idx, ts in enumerate(hourly_index):
        if np.isfinite(raw_pm25[idx]).all():
            obs_map[ts.isoformat()] = raw_pm25[idx]

    verified: list[dict] = []
    for rec in history_rows[-max_rows:]:
        origin_wib = rec.get("origin_wib", "")
        for h_str, h_data in rec.get("forecasts", {}).items():
            target_utc = h_data.get("target_utc")
            if target_utc not in obs_map:
                continue
            actual_vec = obs_map[target_utc]
            per_st = {}
            abs_errs = []
            for s_idx, sname in enumerate(station_names):
                pred_val = h_data.get("predictions", {}).get(sname, {}).get("pm25_pred")
                if pred_val is None:
                    continue
                act_val = float(actual_vec[s_idx])
                err = float(pred_val) - act_val
                abs_errs.append(abs(err))
                per_st[sname] = {
                    "pred": round(float(pred_val), 2),
                    "actual": round(act_val, 2),
                    "abs_err": round(abs(err), 2),
                }
            if abs_errs:
                verified.append(
                    {
                        "origin_wib": origin_wib,
                        "horizon": int(h_str),
                        "target_utc": target_utc,
                        "target_wib": h_data.get("target_wib", ""),
                        "mae": round(float(np.mean(abs_errs)), 2),
                        "stations": per_st,
                    }
                )
    return verified[-100:]


def run_live_forecast(
    data_dir: Path,
    checkpoint_dir: Path,
    output_dir: Path,
    model_key: str = "B5_CIST_Gauss_Gated",
    weather_provider: str | None = None,
    history_hours: int = 24,
) -> dict:
    """Run live multi-horizon inference and atomically write latest_forecast.json."""
    ckpts = discover_checkpoints(checkpoint_dir, model_key)
    if not ckpts:
        raise FileNotFoundError(
            f"No checkpoints matching '{model_key}_h*.pt' found in {checkpoint_dir.resolve()}. "
            "Run scripts/run_jogja_fusion.py first."
        )

    # Peek at first checkpoint for shared metadata (lookback & weather provider)
    first_ckpt = torch.load(next(iter(ckpts.values())), map_location="cpu", weights_only=False)
    lookback = int(first_ckpt["lookback_window"])
    provider = weather_provider or str(first_ckpt.get("weather_provider", "open_meteo"))
    if provider == "oracle":
        provider = "open_meteo"

    horizons = sorted(ckpts.keys())
    live_inputs = prepare_jogja_live_inputs(
        data_dir=data_dir,
        horizons=horizons,
        lookback_window=lookback,
        weather_provider=provider,  # type: ignore[arg-type]
        history_hours=history_hours,
    )

    station_names = live_inputs.station_names
    forecasts_out: dict[str, dict] = {}

    for h, ckpt_path in ckpts.items():
        if h not in live_inputs.future_by_horizon:
            continue
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        hist_scaler = FeatureBlockScaler.from_dict(ckpt["hist_scaler"])
        future_scaler = FeatureBlockScaler.from_dict(ckpt["future_scaler"])
        adj_tensor = torch.tensor(ckpt["adj_weights"], dtype=torch.float32)

        fut_entry = live_inputs.future_by_horizon[h]
        w_raw = np.asarray(fut_entry["w_future_raw"], dtype=np.float64)  # [N, 15]
        c_cal = np.asarray(fut_entry["c_calendar"], dtype=np.float32)    # [N, 6]

        x_norm = hist_scaler.transform(live_inputs.x_hist_raw[None, ...])  # [1, N, L, F_hist]
        w_norm = future_scaler.transform(w_raw[None, ...])                 # [1, N, F_fut]

        x_t = torch.from_numpy(x_norm)
        w_t = torch.from_numpy(w_norm)
        c_t = torch.from_numpy(c_cal[None, ...])

        seed_preds: list[np.ndarray] = []
        feat_attns: list[np.ndarray] = []
        spat_attns: list[np.ndarray] = []
        gates: list[np.ndarray] = []

        model = build_bab3_model(model_key=ckpt["model_key"], **ckpt["model_kwargs"])
        model.eval()
        for state_dict in ckpt["seed_states"]:
            model.load_state_dict(state_dict)
            with torch.no_grad():
                pred_norm, diag = model(x_t, w_t, c_t, adj_tensor)
            pred_np = pred_norm.squeeze(0).squeeze(-1).numpy()  # [N]
            pred_ug = np.clip(hist_scaler.inverse_transform_channel(pred_np, channel_pos=0), 0.0, None)
            seed_preds.append(pred_ug)

            if diag["feature_attn"] is not None:
                feat_attns.append(diag["feature_attn"].squeeze(0).mean(dim=(0, 1)).numpy())
            if diag["spatial_attn"] is not None:
                spat_attns.append(diag["spatial_attn"].squeeze(0).mean(dim=0).numpy())
            if diag["fusion_gate"] is not None:
                gates.append(diag["fusion_gate"].squeeze(0).numpy())  # [N, D]

        preds_stack = np.stack(seed_preds, axis=0)  # [S, N]
        pred_mean = preds_stack.mean(axis=0)
        pred_std = preds_stack.std(axis=0)

        per_station_pred: dict[str, dict] = {}
        for s_idx, sname in enumerate(station_names):
            pm_val = float(pred_mean[s_idx])
            pers_val = float(live_inputs.current_pm25[s_idx])
            cat = pm25_category_id(pm_val)
            per_station_pred[sname] = {
                "pm25_pred": round(pm_val, 2),
                "pm25_std": round(float(pred_std[s_idx]), 2),
                "pm25_persistence": round(pers_val, 2),
                "delta_vs_now": round(pm_val - pers_val, 2),
                "category": cat["label"],
                "category_level": cat["level"],
                "category_color": cat["color"],
                "weather_forecast": {
                    "temp_c": round(float(w_raw[s_idx, 0]), 1),
                    "rh_pct": round(float(w_raw[s_idx, 1]), 1),
                    "precip_mm": round(float(w_raw[s_idx, 2]), 2),
                    "precip_prob_pct": round(float(w_raw[s_idx, 4]), 0),
                    "wspm_ms": round(float(w_raw[s_idx, 5]), 2),
                    "cloud_pct": round(float(w_raw[s_idx, 9]), 0),
                },
            }

        interp: dict[str, object] = {}
        if feat_attns:
            fa_mean = np.mean(feat_attns, axis=0)
            interp["feature_attention"] = {
                fname: round(float(fa_mean[i]), 4)
                for i, fname in enumerate(ckpt["hist_feature_names"])
            }
        if spat_attns:
            sa_mean = np.mean(spat_attns, axis=0)
            interp["spatial_attention_3x3"] = [[round(float(v), 4) for v in row] for row in sa_mean]
        if gates:
            g_arr = np.mean(gates, axis=0)  # [N, D]
            interp["fusion_gate_mean"] = round(float(g_arr.mean()), 4)
            interp["fusion_gate_per_station"] = {
                sname: round(float(g_arr[i].mean()), 4) for i, sname in enumerate(station_names)
            }

        forecasts_out[str(h)] = {
            "horizon_hours": int(h),
            "target_utc": fut_entry["target_utc"],
            "target_wib": fut_entry["target_wib"],
            "forecast_issued_utc": fut_entry["issued_utc"],
            "forecast_issued_wib": fut_entry["issued_wib"],
            "predictions": per_station_pred,
            "interpretability": interp,
            "offline_test_metrics": ckpt.get("test_metrics", {}),
        }

    now_utc = datetime.now(timezone.utc)
    now_wib = pd.Timestamp(now_utc).tz_convert("Asia/Jakarta").strftime("%Y-%m-%d %H:%M WIB")

    # Compact record for append-only history log
    history_record = {
        "generated_at_utc": now_utc.isoformat(),
        "origin_utc": live_inputs.origin_utc.isoformat(),
        "origin_wib": live_inputs.origin_wib,
        "model_key": model_key,
        "weather_provider": provider,
        "forecasts": {
            h_str: {
                "target_utc": f["target_utc"],
                "target_wib": f["target_wib"],
                "predictions": {
                    sname: {"pm25_pred": v["pm25_pred"]}
                    for sname, v in f["predictions"].items()
                },
            }
            for h_str, f in forecasts_out.items()
        },
    }
    history_path = output_dir / "forecast_history.jsonl"
    all_history = _append_history_if_new(history_path, history_record)
    verified_history = _verify_history_against_observations(all_history, data_dir, station_names)

    recent_obs_series: dict[str, list[float | None]] = {}
    for s_idx, sname in enumerate(station_names):
        recent_obs_series[sname] = [
            None if not np.isfinite(val) else round(float(val), 2)
            for val in live_inputs.recent_pm25_filled[:, s_idx]
        ]

    current_stations: dict[str, dict] = {}
    for sname, cw in live_inputs.current_weather.items():
        cat = pm25_category_id(cw["pm25"])
        current_stations[sname] = {
            **{k: round(v, 2) for k, v in cw.items()},
            "category": cat["label"],
            "category_level": cat["level"],
            "category_color": cat["color"],
        }

    payload = {
        "dataset": "jogja_live",
        "generated_at_utc": now_utc.isoformat(),
        "generated_at_wib": now_wib,
        "origin_utc": live_inputs.origin_utc.isoformat(),
        "origin_wib": live_inputs.origin_wib,
        "model_key": model_key,
        "model_label": first_ckpt.get("label", model_key),
        "weather_provider": provider,
        "lookback_window": lookback,
        "train_time_range_wib": first_ckpt.get("train_time_range_wib", "-"),
        "gaussian_sigma_km": first_ckpt.get("gaussian_sigma_km"),
        "station_names": station_names,
        "current_observations": current_stations,
        "recent_history": {
            "timestamps_utc": live_inputs.recent_timestamps_utc,
            "timestamps_wib": live_inputs.recent_timestamps_wib,
            "pm25": recent_obs_series,
        },
        "forecasts": forecasts_out,
        "verified_history": verified_history,
        "audit": live_inputs.audit,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = output_dir / "latest_forecast.json.tmp"
    final_path = output_dir / "latest_forecast.json"
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, final_path)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run operational live Yogyakarta PM2.5 forecasting using trained BAB 3 checkpoints."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/home/iqair/iqair-collector/data"),
        help="Path to live collector CSV folder (or data/scrapped).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("outputs/jogja_fusion_open_meteo/checkpoints"),
        help="Folder containing saved <model_key>_h<H>.pt checkpoints.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/live_jogja"),
        help="Output folder for latest_forecast.json and forecast_history.jsonl.",
    )
    parser.add_argument("--model-key", type=str, default="B5_CIST_Gauss_Gated")
    parser.add_argument("--weather-provider", choices=["open_meteo", "bmkg"], default=None)
    parser.add_argument("--history-hours", type=int, default=24)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir
    if not data_dir.exists() and Path("data/scrapped").exists():
        data_dir = Path("data/scrapped")

    result = run_live_forecast(
        data_dir=data_dir,
        checkpoint_dir=args.checkpoint_dir,
        output_dir=args.output_dir,
        model_key=args.model_key,
        weather_provider=args.weather_provider,
        history_hours=args.history_hours,
    )
    horizons_done = sorted(int(k) for k in result["forecasts"].keys())
    print(
        f"[OK] Live forecast generated at {result['generated_at_wib']} | "
        f"Origin: {result['origin_wib']} | Model: {result['model_key']} | "
        f"Horizons: {horizons_done} | Verified points: {len(result['verified_history'])}"
    )
    for h_str in sorted(result["forecasts"].keys(), key=int):
        f = result["forecasts"][h_str]
        summary = ", ".join(
            f"{s}: {v['pm25_pred']:.1f} ({v['category']})"
            for s, v in f["predictions"].items()
        )
        print(f"  +{h_str:>2s}h ({f['target_wib']}): {summary}")


if __name__ == "__main__":
    main()
