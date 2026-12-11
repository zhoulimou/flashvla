#!/bin/bash
# Kill the lane runner if it exceeds 14h (expected ~11h), so the recovery gate can proceed.
set -u
L=/home/data/flashvla/logs/full2000_lane_deadline.log
START=$(date +%s)
while pgrep -f "[r]un_full2000_lanes.sh" >/dev/null 2>&1; do
  NOW=$(date +%s)
  if [ $((NOW - START)) -gt 50400 ]; then
    echo "$(date '+%F %T') lane deadline 14h exceeded, killing runner" >> "$L"
    pkill -9 -f "[r]un_full2000_lanes.sh" 2>/dev/null
    break
  fi
  sleep 300
done
