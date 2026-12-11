#!/bin/bash
# Full 2000-episode eval for a finalist cfg checkpoint (21-way on chips 0-6).
# Usage: eval_cfg_full.sh <policy_dir> <cell> [n_action_steps]
set -u
R=/home/data/flashvla/rsi-remote
PY=/root/miniconda3/envs/flashvla-npu/bin/python
POLICY=${1:?usage: eval_cfg_full.sh <policy_dir> <cell> [n_action_steps]}
CELL=${2:?cell}
N=${3:-10}
OUTROOT=${OUTROOT:-$R/eval_cfg_full}
CHIPS=${CHIPS:-0,1,2,3,4,5,6,7}
SLOTS=${SLOTS:-3}
if pgrep -f "flashvla[.]train" >/dev/null 2>&1; then echo "ABORT: training is running"; exit 1; fi
mkdir -p "$OUTROOT"
"$PY" "$R/fast/panel_cell.py" --cell "$CELL" --recipe "$R/recipes/full2000.json" \
  --panel panel --policy "$POLICY" --out-root "$OUTROOT" --overlap 0 \
  --n-action-steps "$N" --skip 0 --chips "$CHIPS" --slots-per-chip "$SLOTS" \
  --attempts 4 --stall-minutes 40
