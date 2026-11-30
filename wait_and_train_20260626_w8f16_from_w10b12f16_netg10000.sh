#!/usr/bin/env bash
set -euo pipefail
BASE_PTH="/defaultShare/oritek_datasets/user-fs/c0367/01_code/Oritek-master-ABNR/experiments/20260626_TBNRV0d4_IMX385_60frm_20lmv_dynbright2_Idiff_w10b12f16/models/net_g_10000.pth"
TRAIN_YML="/defaultShare/oritek_datasets/user-fs/c0367/01_code/Oritek-master-ABNR/options/train/ABNR/train_20260626_w8f16_from_w10b12f16_netg10000.yml"
CODE_DIR="/defaultShare/oritek_datasets/user-fs/c0367/01_code/Oritek-master-ABNR/code"
PYTHON_BIN="/home/z0428/miniforge3/envs/py38/bin/python"
TRAIN_STDOUT="/defaultShare/oritek_datasets/user-fs/c0367/01_code/Oritek-master-ABNR/experiments/20260626_TBNRV0d4_IMX385_60frm_20lmv_dynbright2_Idiff_w8f16_from_w10b12f16_netg10000/train_stdout.log"
GPU_ID="${GPU_ID:-0}"

echo "[$(date '+%F %T')] waiting for $BASE_PTH"
while [ ! -f "$BASE_PTH" ]; do
  echo "[$(date '+%F %T')] not found yet, sleep 3600s"
  sleep 3600
done

echo "[$(date '+%F %T')] found $BASE_PTH"
echo "[$(date '+%F %T')] start w8 QAT on CUDA_VISIBLE_DEVICES=$GPU_ID"
cd "$CODE_DIR"
CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON_BIN" train_quant.py -opt "$TRAIN_YML" > "$TRAIN_STDOUT" 2>&1
status=$?
echo "[$(date '+%F %T')] train_quant.py exited with status $status"
exit $status
