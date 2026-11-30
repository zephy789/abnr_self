#!/usr/bin/env bash
set -euo pipefail

ROOT="/defaultShare/oritek_datasets/user-fs/c0367/01_code/Oritek-master-ABNR"
PY="/home/z0428/miniforge3/envs/py310/bin/python"
LOG_DIR="${ROOT}/experiments/20260618_train_jobs"
BASE_PTH="${ROOT}/experiments/20260615_TBNRV0d4_colorloss2_IMX385_60frm_slip_20lmv_dpx100_adbx01_dynbright2_Idiff_w16f16/models/net_g_13000.pth"
A_QDQ_PTH="${ROOT}/experiments/20260615_TBNRV0d4_colorloss2_IMX385_60frm_slip_20lmv_dpx100_adbx01_dynbright2_Idiff_w16f16/models/net_g_13000_all_w8maxmin_asym_qdq.pth"
B_FP_LATEST="${ROOT}/experiments/20260618_TBNRV0d4_fp_fromscratch_hidden_colorloss_quantfriendly/models/net_g_latest.pth"

mkdir -p "${LOG_DIR}"

prepare_a() {
  if [[ -f "${A_QDQ_PTH}" ]]; then
    echo "[prepare_a] exists: ${A_QDQ_PTH}"
    return 0
  fi

  echo "[prepare_a] generating asymmetric max-min W8 QDQ checkpoint"
  "${PY}" "${ROOT}/code/tools/gen_checkpoint_all_w8maxmin.py" \
    "${BASE_PTH}" \
    --output "${A_QDQ_PTH}" \
    --report "${A_QDQ_PTH%.pth}.json"
}

train_a() {
  prepare_a
  echo "[train_a] launching on device 3"
  setsid bash -lc "cd '${ROOT}/code' && CUDA_VISIBLE_DEVICES=3 '${PY}' train_quant.py -opt '${ROOT}/options/train/ABNR/train_20260618_A_w8asymmaxmin_from_20260615.yml'" \
    > "${LOG_DIR}/train_A_w8asymmaxmin_from_20260615.log" 2>&1 < /dev/null &
  echo $! > "${LOG_DIR}/train_A.pid"
  echo "[train_a] pid=$(cat "${LOG_DIR}/train_A.pid")"
}

train_b() {
  echo "[train_b] launching on device 4"
  setsid bash -lc "cd '${ROOT}/code' && CUDA_VISIBLE_DEVICES=4 '${PY}' train.py -opt '${ROOT}/options/train/ABNR/train_20260618_B_fp_fromscratch_hidden_colorloss.yml'" \
    > "${LOG_DIR}/train_B_fp_fromscratch_hidden.log" 2>&1 < /dev/null &
  echo $! > "${LOG_DIR}/train_B.pid"
  echo "[train_b] pid=$(cat "${LOG_DIR}/train_B.pid")"
}

train_d() {
  if [[ ! -f "${B_FP_LATEST}" ]]; then
    echo "[train_d] skip: waiting for B checkpoint: ${B_FP_LATEST}" >&2
    return 2
  fi

  echo "[train_d] launching on device 7"
  setsid bash -lc "cd '${ROOT}/code' && CUDA_VISIBLE_DEVICES=7 '${PY}' train_quant.py -opt '${ROOT}/options/train/ABNR/train_20260618_D_oldstyle_w8_from_fp_hidden.yml'" \
    > "${LOG_DIR}/train_D_oldstyle_w8_from_fp_hidden.log" 2>&1 < /dev/null &
  echo $! > "${LOG_DIR}/train_D.pid"
  echo "[train_d] pid=$(cat "${LOG_DIR}/train_D.pid")"
}

case "${1:-help}" in
  prepare_a)
    prepare_a
    ;;
  train_a)
    train_a
    ;;
  train_b)
    train_b
    ;;
  train_d)
    train_d
    ;;
  all_now)
    train_a
    train_b
    train_d || true
    ;;
  help|*)
    cat <<'USAGE'
Usage:
  bash code/run_train_20260618_abnr_quant_experiments.sh prepare_a
  bash code/run_train_20260618_abnr_quant_experiments.sh train_a
  bash code/run_train_20260618_abnr_quant_experiments.sh train_b
  bash code/run_train_20260618_abnr_quant_experiments.sh train_d
  bash code/run_train_20260618_abnr_quant_experiments.sh all_now

Experiments:
  A: 20260615 net_g_13000 -> asymmetric max-min W8 QDQ init -> old tensor W8/F16 QAT.
  B: float training from scratch, no pre-frame input, hidden only, with color loss.
  D: conservative old-style W8/F16 QAT from B's float checkpoint.

Note:
  The learnable tensor QDQ scale/zero-point training requested as experiment C is not
  supported by the current train_quant/distiller path yet. It needs a new trainable
  fake-quant module before it can be launched safely.
USAGE
    ;;
esac
