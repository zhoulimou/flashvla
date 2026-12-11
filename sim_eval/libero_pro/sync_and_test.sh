#!/bin/bash
# Sync this worktree to .10 and run pytest inside the flashvla-npu env.
# Usage: bash sim_eval/libero_pro/sync_and_test.sh [pytest args...]
set -uo pipefail
KEY=/Users/limou/projects/PI_0p5_FlashVLA/.ssh/id_ed25519_45
HOST="${HOST:?set HOST to <user>@<host> of the LIBERO-Pro server}"
WS=/home/data/libero-pro/dev-workspace
SSHOPTS=(-i "$KEY" -o UserKnownHostsFile=/tmp/kh_cluster -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15)
REPO="$(cd "$(dirname "$0")/../.." && pwd)"

ssh "${SSHOPTS[@]}" "$HOST" "rm -rf '$WS' && mkdir -p '$WS'" || exit 9
COPYFILE_DISABLE=1 tar -C "$REPO" -czf - --exclude=.git --exclude=__pycache__ \
  --exclude='*.pyc' --exclude='._*' . \
  | ssh "${SSHOPTS[@]}" "$HOST" "tar -C '$WS' --warning=no-timestamp -xzf -" || exit 9

ssh "${SSHOPTS[@]}" "$HOST" "source /usr/local/Ascend/ascend-toolkit/set_env.sh && \
  source /root/miniconda3/etc/profile.d/conda.sh && conda activate flashvla-npu && \
  cd '$WS' && PYTHONPATH='$WS':\$PYTHONPATH python -m pytest $*"
