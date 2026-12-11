#!/bin/bash
# Sequential full-2000 confirmation, one eval (24-way) at a time, memory-gated.
set -u
W=/home/data/flashvla
L=$W/logs
R=$W/rsi-remote

pick() {
  local w=$1 ck=$2
  if [ -d "$w" ]; then echo "$w"; elif [ -d "$ck" ]; then echo "$ck"; else echo ""; fi
}

run_cell() {
  local cell=$1 pol=$2 n=$3
  if [ -z "$pol" ]; then
    echo "[full $(date '+%F %T')] SKIP $cell (no policy)"
    return 1
  fi
  if [ -f "$R/eval_cfg_full/${cell}_full/DONE" ]; then
    echo "[full $(date '+%F %T')] SKIP $cell (done)"
    return 0
  fi
  local attempt
  for attempt in 1 2; do
    local avail
    avail=$(free -g | awk '/^Mem:/{print $7}')
    while [ "${avail:-0}" -lt 400 ]; do
      echo "[full $(date '+%F %T')] wait memory avail=${avail}G (<400G)"
      sleep 120
      avail=$(free -g | awk '/^Mem:/{print $7}')
    done
    echo "[full $(date '+%F %T')] start $cell attempt $attempt avail=${avail}G"
    bash "$W/eval_cfg_full.sh" "$pol" "${cell}_full" "$n" > "$L/full2000_${cell}.log" 2>&1
    if [ -f "$R/eval_cfg_full/${cell}_full/DONE" ]; then
      echo "[full $(date '+%F %T')] done $cell"
      return 0
    fi
    echo "[full $(date '+%F %T')] incomplete $cell attempt $attempt"
    sleep 60
  done
  echo "[full $(date '+%F %T')] FAILED $cell"
  return 1
}

P0=$(pick "$W/weights/pi05_libero_FlashVLA_ascend_n4c10_ft10k" "$W/train_cfg_n4c10/checkpoints/010000/pretrained_model")
P1=$(pick "$W/weights/pi05_libero_FlashVLA_ascend_n3c10_ft10k" "$W/train_cfg_n3c10/checkpoints/010000/pretrained_model")
P2=$(pick "$W/weights/pi05_libero_FlashVLA_ascend_n5c10_ft10k" "$W/train_cfg_n5c10_8c/checkpoints/010000/pretrained_model")
P3=$(pick "$W/weights/pi05_libero_FlashVLA_ascend_n2c20_ft10k" "$W/train_cfg_n2c20/checkpoints/010000/pretrained_model")
P4=$(pick "$W/weights/pi05_libero_FlashVLA_ascend_n5c8_ft10k" "$W/train_cfg_n5c8_8c/checkpoints/010000/pretrained_model")
P5=$(pick "$W/weights/pi05_libero_FlashVLA_ascend_n8c5_ft10k" "$W/train_cfg_n8c5_8c/checkpoints/010000/pretrained_model")

run_cell n3c10 "$P1" 10
run_cell n4c10 "$P0" 10
run_cell n5c10 "$P2" 10
run_cell n2c20 "$P3" 10
run_cell n5c8 "$P4" 5
run_cell n8c5 "$P5" 5
echo FULL2000_DONE
