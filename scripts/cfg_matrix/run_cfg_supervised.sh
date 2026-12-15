#!/bin/bash
# One cfg-matrix run, 7 cards (0-6), auto-resume + guards.
# Usage: run_cfg_supervised.sh <config.yaml> [num_cards]
set -u
CONFIG=${1:?usage: run_cfg_supervised.sh <config.yaml> [num_cards]}
NUM=${2:-8}
CARDS=${CARDS:-0,1,2,3,4,5,6,7}
REPO="${REPO:?set REPO to the path of the flashvla repository}"
OUT=$(grep -m1 '^output_dir:' "$CONFIG" | awk '{print $2}')
TAG=$(basename "$CONFIG" .yaml)
LOG=/home/data/flashvla/logs/train_${TAG}.log
SUP=/home/data/flashvla/logs/train_${TAG}.supervisor.log
mkdir -p /home/data/flashvla/logs
say(){ echo "[sup $(date '+%F %T')] $*" | tee -a "$SUP"; }

[ -n "$OUT" ] || { say "cannot parse output_dir from $CONFIG"; exit 1; }

for attempt in 1 2 3 4 5; do
  free=$(df -BG --output=avail /home/data | tail -1 | tr -dc '0-9')
  if [ "${free:-0}" -lt 120 ]; then say "ABORT disk free=${free}G < 120G"; exit 2; fi
  nfree=$(npu-smi info 2>/dev/null | grep -E "No running processes found in NPU ($(echo "$CARDS" | tr ',' '|'))" | wc -l)
  for _w in 1 2 3 4 5 6 7 8 9 10; do
    [ "$nfree" -eq "$NUM" ] && break
    sleep 30
    nfree=$(npu-smi info 2>/dev/null | grep -E "No running processes found in NPU ($(echo "$CARDS" | tr ',' '|'))" | wc -l)
  done
  if [ "$nfree" -ne "$NUM" ]; then say "ABORT chips busy free=$nfree/$NUM"; exit 3; fi
  say "attempt $attempt start out=$OUT free=${free}G"
  ASCEND_RT_VISIBLE_DEVICES="$CARDS" bash "$REPO/train_pro_ft.sh" "$CONFIG" "$NUM" >> "$LOG" 2>&1
  rc=$?
  if grep -q "End of FlashVLA training" "$LOG"; then
    say "DONE rc=$rc"; echo DONE > "$OUT/DONE"; exit 0
  fi
  say "attempt $attempt exited rc=$rc without completion"
  if [ -d "$OUT" ] && [ ! -e "$OUT/checkpoints/last" ]; then
    say "no resumable checkpoint; cleaning $OUT"
    rm -rf "$OUT"
  fi
  sleep 60
done
say "FAILED after 5 attempts"; exit 4
