#!/bin/bash
# Authoritative completion gate for the 6-cell full2000:
# wait for lane runner + panels to exit, then rerun any missing cell sequentially at 24-way.
set -u
W=/home/data/flashvla
L=$W/logs
R=$W/rsi-remote
LOG=$L/full2000_recovery.log

log() { echo "[recover $(date '+%F %T')] $*" | tee -a "$LOG"; }

pick() {
  local w=$1 ck=$2
  if [ -d "$w" ]; then echo "$w"; elif [ -d "$ck" ]; then echo "$ck"; else echo ""; fi
}

run_missing() {
  local cell=$1 pol=$2 n=$3
  if [ -z "$pol" ]; then log "SKIP $cell (no policy)"; return 1; fi
  if [ -f "$R/eval_cfg_full/${cell}_full/DONE" ]; then log "OK $cell"; return 0; fi
  local attempt avail
  for attempt in 1 2; do
    avail=$(free -g | awk '/^Mem:/{print $7}')
    while [ "${avail:-0}" -lt 400 ]; do
      log "$cell wait memory avail=${avail}G (<400G)"
      sleep 120
      avail=$(free -g | awk '/^Mem:/{print $7}')
    done
    log "RUN $cell attempt $attempt avail=${avail}G"
    SLOTS=3 bash "$W/eval_cfg_full.sh" "$pol" "${cell}_full" "$n" > "$L/full2000_${cell}.log" 2>&1
    if [ -f "$R/eval_cfg_full/${cell}_full/DONE" ]; then log "DONE $cell"; return 0; fi
    log "INCOMPLETE $cell attempt $attempt"
    sleep 60
  done
  return 1
}

P0=$(pick "$W/weights/pi05_libero_FlashVLA_ascend_n4c10_ft10k" "$W/train_cfg_n4c10/checkpoints/010000/pretrained_model")
P1=$(pick "$W/weights/pi05_libero_FlashVLA_ascend_n3c10_ft10k" "$W/train_cfg_n3c10/checkpoints/010000/pretrained_model")
P2=$(pick "$W/weights/pi05_libero_FlashVLA_ascend_n5c10_ft10k" "$W/train_cfg_n5c10_8c/checkpoints/010000/pretrained_model")
P3=$(pick "$W/weights/pi05_libero_FlashVLA_ascend_n2c20_ft10k" "$W/train_cfg_n2c20/checkpoints/010000/pretrained_model")
P4=$(pick "$W/weights/pi05_libero_FlashVLA_ascend_n5c8_ft10k" "$W/train_cfg_n5c8_8c/checkpoints/010000/pretrained_model")
P5=$(pick "$W/weights/pi05_libero_FlashVLA_ascend_n8c5_ft10k" "$W/train_cfg_n8c5_8c/checkpoints/010000/pretrained_model")

log "gate start; waiting for lane runner to exit"
for i in $(seq 1 480); do
  pgrep -f "[r]un_full2000_lanes.sh" >/dev/null 2>&1 || break
  sleep 120
done
log "lane runner gone; waiting for panels to exit"
for i in $(seq 1 30); do
  pgrep -f "[p]anel_cell.py" >/dev/null 2>&1 || break
  sleep 60
done
if pgrep -f "[p]anel_cell.py" >/dev/null 2>&1; then
  log "leftover panels after wait; killing"
  pkill -9 -f "[p]anel_cell.py" 2>/dev/null
  pkill -9 -f "[e]val_shard.py run" 2>/dev/null
  pkill -9 -f "[e]val.py .*eval_cfg_full" 2>/dev/null
  sleep 10
fi

# Check and fill every cell; order puts the headline A1/A0 first.
run_missing n3c10 "$P1" 10
run_missing n4c10 "$P0" 10
run_missing n5c10 "$P2" 10
run_missing n2c20 "$P3" 10
run_missing n5c8 "$P4" 5
run_missing n8c5 "$P5" 5

missing=""
for c in n3c10 n4c10 n5c10 n2c20 n5c8 n8c5; do
  [ -f "$R/eval_cfg_full/${c}_full/DONE" ] || missing="$missing $c"
done
if [ -z "$missing" ]; then
  log "ALL_SIX_DONE"
else
  log "ALL_SIX_MISSING:$missing"
fi
