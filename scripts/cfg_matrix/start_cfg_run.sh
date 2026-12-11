#!/bin/bash
# Detached starter with a single-instance guard.
set -u
CONFIG=${1:?usage: start_cfg_run.sh <config.yaml> [num_cards]}
NUM=${2:-8}
TAG=$(basename "$CONFIG" .yaml)
if pgrep -f "run_cfg_supervised.sh $CONFIG" >/dev/null 2>&1; then
  echo "already running: $TAG"; exit 1
fi
setsid nohup bash /home/data/flashvla/run_cfg_supervised.sh "$CONFIG" "$NUM" \
  >> "/home/data/flashvla/logs/train_${TAG}.supervisor.out" 2>&1 &
echo "started $TAG pid=$!"
