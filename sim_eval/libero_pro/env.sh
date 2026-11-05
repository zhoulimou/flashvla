#!/bin/bash
# Fixed paths for LIBERO-Pro2.0 on .10.  Source this from runner scripts.
#
# The simulator-side variables (MUJOCO_GL=egl, PYOPENGL_PLATFORM=egl,
# LIBERO_PRO_ROOT, LIBERO_CONFIG_PATH, LIBERO_REMOTE_*_ROOT) are written by
# the bundle's configure.sh into server.env; start.sh sources them.
# Rendering is Mesa llvmpipe (no NVIDIA on this host).
export LIBERO_PRO_BUNDLE=/home/data/libero-pro/LIBERO-Pro-evaluation
export LIBERO_PRO_ENV=/home/data/libero-pro/env
export LIBERO_PRO_WEIGHTS=/home/data/libero-pro/weights

# Reused from the parallel FlashVLA optimization run: verified -28% latency
# with bit-identical episodes on 910B3.
export TASK_QUEUE_ENABLE=2

# llvmlite 0.41 on aarch64 asserts in RuntimeDyldELF; the simulator falls back
# to pure Python and the zero-action smoke passes.
export NUMBA_DISABLE_JIT=1

# .10 cannot reach huggingface.co. The paligemma tokenizer is already in the
# local HF cache; force offline so transformers does not hang in SYN-SENT.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# One line per runner: shape/range of the first 7D action.
export LIBERO_PRO_DEBUG_ACTION="${LIBERO_PRO_DEBUG_ACTION:-1}"

if [ -f "$LIBERO_PRO_BUNDLE/client.env" ]; then
  set -a
  # shellcheck disable=SC1091
  . "$LIBERO_PRO_BUNDLE/client.env"
  set +a
fi
