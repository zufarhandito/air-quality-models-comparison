#!/usr/bin/env bash
set -euo pipefail

APP_DIR="/home/iqair/chauhanreplica"
DATA_DIR="/home/iqair/iqair-collector/data"
CKPT_DIR="${APP_DIR}/outputs/jogja_fusion_open_meteo/checkpoints"
OUT_DIR="${APP_DIR}/outputs/live_jogja"

cd "${APP_DIR}"
"${APP_DIR}/.venv/bin/python" "${APP_DIR}/scripts/predict_jogja_live.py" \
  --data-dir "${DATA_DIR}" \
  --checkpoint-dir "${CKPT_DIR}" \
  --output-dir "${OUT_DIR}" \
  --model-key "B5_CIST_Gauss_Gated"
