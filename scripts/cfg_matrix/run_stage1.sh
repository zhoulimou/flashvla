#!/bin/bash
set -u
W=/home/data/flashvla
L=$W/logs
run_one(){
  TAG=$1; OUT=$2; NAME=$3; CELL=$4
  CONF="${REPO:?set REPO to the path of the flashvla repository}"/train/configs/pi05/libero/cfg_matrix/${TAG}.yaml
  echo "[stage1 $(date '+%F %T')] start $TAG"
  bash "$W/start_cfg_run.sh" "$CONF" 7
  while true; do
    grep -q "End of FlashVLA training" "$L/train_${TAG}.log" 2>/dev/null && break
    if grep -q "FAILED after 5 attempts" "$L/train_${TAG}.supervisor.log" 2>/dev/null; then
      echo "[stage1 $(date '+%F %T')] FAILED $TAG"; return 1
    fi
    sleep 60
  done
  for i in $(seq 1 30); do pgrep -f "flashvla.train --config_path=.*${TAG}" >/dev/null || break; sleep 10; done
  sleep 20
  [ -e "$W/weights/$NAME" ] || cp -a "$OUT/checkpoints/010000/pretrained_model" "$W/weights/$NAME"
  echo "[stage1 $(date '+%F %T')] eval $TAG"
  bash "$W/eval_cfg_cell.sh" "$OUT/checkpoints/010000/pretrained_model" "$CELL" 10
  echo "[stage1 $(date '+%F %T')] done $TAG"
}
run_one cfg_n3c10_ft10k "$W/train_cfg_n3c10" pi05_libero_FlashVLA_ascend_n3c10_ft10k n3c10_10k
run_one cfg_n2c20_ft10k "$W/train_cfg_n2c20" pi05_libero_FlashVLA_ascend_n2c20_ft10k n2c20_10k
echo STAGE1_DONE
