#!/bin/bash
# Max-throughput full2000: 3 lanes (2x16-way + 1x8-way) = 40 concurrent tasks.
# A3 slow lane starts immediately alongside A1 (24-way); A0/A2 lanes start after A1.
set -u
W=/home/data/flashvla
L=$W/logs
R=$W/rsi-remote

pick() {
  local w=$1 ck=$2
  if [ -d "$w" ]; then echo "$w"; elif [ -d "$ck" ]; then echo "$ck"; else echo ""; fi
}

run_cell() {
  local cell=$1 pol=$2 n=$3 slots=$4
  if [ -z "$pol" ]; then echo "[lane $(date '+%F %T')] SKIP $cell (no policy)"; return 1; fi
  if [ -f "$R/eval_cfg_full/${cell}_full/DONE" ]; then echo "[lane $(date '+%F %T')] SKIP $cell (done)"; return 0; fi
  local attempt avail
  for attempt in 1 2; do
    avail=$(free -g | awk '/^Mem:/{print $7}')
    while [ "${avail:-0}" -lt 200 ]; do
      echo "[lane $(date '+%F %T')] $cell wait memory avail=${avail}G (<200G)"
      sleep 120
      avail=$(free -g | awk '/^Mem:/{print $7}')
    done
    echo "[lane $(date '+%F %T')] start $cell slots=$slots avail=${avail}G"
    if [ "$slots" -le 1 ]; then export FORCE_ALL_CHIPS=1; else unset FORCE_ALL_CHIPS; fi
    SLOTS=$slots bash "$W/eval_cfg_full.sh" "$pol" "${cell}_full" "$n" > "$L/full2000_${cell}.log" 2>&1
    if [ -f "$R/eval_cfg_full/${cell}_full/DONE" ]; then
      echo "[lane $(date '+%F %T')] done $cell"
      return 0
    fi
    echo "[lane $(date '+%F %T')] incomplete $cell attempt $attempt"
    sleep 60
  done
  echo "[lane $(date '+%F %T')] FAILED $cell"
  return 1
}

P0=$(pick "$W/weights/pi05_libero_FlashVLA_ascend_n4c10_ft10k" "$W/train_cfg_n4c10/checkpoints/010000/pretrained_model")
P1=$(pick "$W/weights/pi05_libero_FlashVLA_ascend_n3c10_ft10k" "$W/train_cfg_n3c10/checkpoints/010000/pretrained_model")
P2=$(pick "$W/weights/pi05_libero_FlashVLA_ascend_n5c10_ft10k" "$W/train_cfg_n5c10_8c/checkpoints/010000/pretrained_model")
P3=$(pick "$W/weights/pi05_libero_FlashVLA_ascend_n2c20_ft10k" "$W/train_cfg_n2c20/checkpoints/010000/pretrained_model")
P4=$(pick "$W/weights/pi05_libero_FlashVLA_ascend_n5c8_ft10k" "$W/train_cfg_n5c8_8c/checkpoints/010000/pretrained_model")
P5=$(pick "$W/weights/pi05_libero_FlashVLA_ascend_n8c5_ft10k" "$W/train_cfg_n8c5_8c/checkpoints/010000/pretrained_model")

# slow lane starts now, alongside A1's 24-way
( run_cell n2c20 "$P3" 10 1 ) &
L3=$!

# wait for A1 (started by the old sequential queue; its parent was killed, the panel continues)
waited=0
while [ ! -f "$R/eval_cfg_full/n3c10_full/DONE" ]; do
  if ! pgrep -f "[p]anel_cell.py --cell n3c10_full" >/dev/null 2>&1; then
    echo "[lane $(date '+%F %T')] A1 panel gone without DONE"
    break
  fi
  sleep 60
  waited=$((waited + 1))
  if [ "$waited" -gt 360 ]; then echo "[lane $(date '+%F %T')] A1 wait timeout"; break; fi
done
echo "[lane $(date '+%F %T')] A1 phase over, starting A0/A2 lanes"

# two 16-way lanes
( run_cell n4c10 "$P0" 10 2; run_cell n5c8 "$P4" 5 2 ) &
L1=$!
( run_cell n5c10 "$P2" 10 2; run_cell n8c5 "$P5" 5 2 ) &
L2=$!

wait "$L1" "$L2"
wait "$L3"
echo ALL_DONE
