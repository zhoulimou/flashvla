#!/bin/bash
# Single-episode LIBERO-Pro smoke.  Run on .10 from the synced workspace:
#   cd /home/data/libero-pro/workspace && bash sim_eval/libero_pro/run_smoke.sh
# Env: MODEL_PATH, OUT, LIBERO_PRO_BUNDLE (via env.sh).
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
WS="$(cd "$HERE/../.." && pwd)"
# shellcheck disable=SC1091
source "$HERE/env.sh"

BUNDLE="$LIBERO_PRO_BUNDLE"
CLIENT_PY="$LIBERO_PRO_ENV/bin/python"
MODEL_PY="${MODEL_PY:-/root/miniconda3/envs/flashvla-npu/bin/python}"
OUT="${OUT:-$HERE/results/smoke}"
MODEL_PATH="${MODEL_PATH:-$LIBERO_PRO_WEIGHTS/pi05_base}"
SMOKE_CHIP="${SMOKE_CHIP:-0}"
SUITE="${SUITE:-libero_goal}"
CASE="${CASE:-BASE}"
mkdir -p "$OUT"
cd "$BUNDLE"

"$CLIENT_PY" service-source/scripts/run_grouped_eval.py \
  --base-url "$LIBERO_REMOTE_URL" plan \
  --split test --group base --suite "$SUITE" --case "$CASE" --num-seeds 1 --init-state-ids 0 \
  --control-mode relative --output-dir "$OUT/plan"

"$CLIENT_PY" service-source/scripts/run_grouped_eval.py \
  --base-url "$LIBERO_REMOTE_URL" submit \
  --split test --group base --suite "$SUITE" --case "$CASE" --num-seeds 1 --init-state-ids 0 \
  --control-mode relative --output-dir "$OUT/run" > "$OUT/submit.json"

RUN_ID="$("$CLIENT_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["run_id"])' "$OUT/submit.json")"
echo "run_id=$RUN_ID"

printf '{"model_path": "%s", "device": "npu"}\n' "$MODEL_PATH" > "$OUT/policy.json"

# torch_npu needs the CANN runtime in this process; the service env does not.
# set_env.sh expands unbound variables, and this script runs under set -u.
set +u
# shellcheck disable=SC1091
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
ASCEND_RT_VISIBLE_DEVICES="$SMOKE_CHIP" PYTHONPATH="$WS:${PYTHONPATH:-}" "$MODEL_PY" service-source/scripts/run_policy.py \
  --base-url "$LIBERO_REMOTE_URL" --run-id "$RUN_ID" --runner-id smoke \
  --adapter-factory sim_eval.libero_pro.adapter:create_adapter \
  --adapter-kwargs "$OUT/policy.json" --output-dir "$OUT/run"

"$CLIENT_PY" service-source/scripts/run_grouped_eval.py \
  --base-url "$LIBERO_REMOTE_URL" export \
  --run-id "$RUN_ID" --output-dir "$OUT/run"
