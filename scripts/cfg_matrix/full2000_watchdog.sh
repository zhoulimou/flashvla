#!/bin/bash
# Memory watchdog for the 3-lane full2000 run.
# If available RAM drops below 50G, kill the 8-slot slow lane to protect the 16-way lanes.
set -u
L=/home/data/flashvla/logs/full2000_mem.log
while pgrep -f "[r]un_full2000_lanes.sh" >/dev/null 2>&1; do
  a=$(free -g | awk '/^Mem:/{print $7}')
  echo "$(date '+%F %T') avail=${a}G" >> "$L"
  if [ "${a:-0}" -lt 50 ]; then
    echo "$(date '+%F %T') LOW avail=${a}G -> kill slow lane n2c20" >> "$L"
    pkill -9 -f "[p]anel_cell.py --cell n2c20_full" 2>/dev/null
    pkill -9 -f "[e]val_shard.py run .*n2c20_full" 2>/dev/null
    pkill -9 -f "[e]val.py .*n2c20_full" 2>/dev/null
    sleep 300
  fi
  sleep 60
done
