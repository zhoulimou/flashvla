#!/bin/bash
# Remote meta-watchdog: restart the recovery gate if it dies before the final marker.
set -u
RLOG=/home/data/flashvla/logs/full2000_recovery.log
MLOG=/home/data/flashvla/logs/full2000_meta.log
while true; do
  if grep -qE "ALL_SIX_DONE|ALL_SIX_MISSING" "$RLOG" 2>/dev/null; then
    echo "$(date '+%F %T') final marker present; meta exits" >> "$MLOG"
    exit 0
  fi
  if ! pgrep -f "[r]un_full2000_recovery.sh" >/dev/null 2>&1; then
    echo "$(date '+%F %T') recovery missing; restarting" >> "$MLOG"
    setsid nohup bash /home/data/flashvla/run_full2000_recovery.sh >> "$RLOG" 2>&1 &
  fi
  sleep 600
done
