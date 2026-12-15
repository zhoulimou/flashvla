#!/bin/bash
# Stage 2: A2(5,10), A5(8,5), A4(5,8) on 8 cards, batch 7 x accum 4 = global 224.
set -u
W=/home/data/flashvla
L=$W/logs
# wait for stage 1 (A3 train + 400 eval) to complete
while ! grep -q "STAGE1_DONE" "$L/stage1.log" 2>/dev/null; do
  if ! pgrep -f "run_stage1.sh" >/dev/null 2>&1; then
    echo "[stage2 $(date '+%F %T')] stage1 ended without STAGE1_DONE"; exit 1
  fi
  sleep 120
done
echo "[stage2 $(date '+%F %T')] stage1 done, starting"
run_one(){
  TAG=$1; OUT=$2; NAME=$3; CELL=$4; NEVAL=$5
  CONF="${REPO:?set REPO to the path of the flashvla repository}"/train/configs/pi05/libero/cfg_matrix/${TAG}.yaml
  echo "[stage2 $(date '+%F %T')] start $TAG"
  bash "$W/start_cfg_run.sh" "$CONF" 8
  while true; do
    grep -q "End of FlashVLA training" "$L/train_${TAG}.log" 2>/dev/null && break
    if grep -q "FAILED after 5 attempts" "$L/train_${TAG}.supervisor.log" 2>/dev/null; then
      echo "[stage2 $(date '+%F %T')] FAILED $TAG"; return 1
    fi
    sleep 60
  done
  for i in $(seq 1 30); do pgrep -f "flashvla.train --config_path=.*${TAG}" >/dev/null || break; sleep 10; done
  sleep 20
  [ -e "$W/weights/$NAME" ] || cp -a "$OUT/checkpoints/010000/pretrained_model" "$W/weights/$NAME"
  echo "[stage2 $(date '+%F %T')] eval $TAG"
  bash "$W/eval_cfg_cell.sh" "$OUT/checkpoints/010000/pretrained_model" "$CELL" "$NEVAL"
  echo "[stage2 $(date '+%F %T')] done $TAG"
}
run_one cfg_n5c10_8c_ft10k "$W/train_cfg_n5c10_8c" pi05_libero_FlashVLA_ascend_n5c10_ft10k n5c10_8c_10k 10
run_one cfg_n8c5_8c_ft10k  "$W/train_cfg_n8c5_8c"  pi05_libero_FlashVLA_ascend_n8c5_ft10k  n8c5_8c_10k  5
run_one cfg_n5c8_8c_ft10k  "$W/train_cfg_n5c8_8c"  pi05_libero_FlashVLA_ascend_n5c8_ft10k  n5c8_8c_10k  5
echo STAGE2_DONE
