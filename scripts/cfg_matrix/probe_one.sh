#!/bin/bash
# Single-process HBM probe on chip 7.
set -u
CONFIG=${1:?config}
REPO="${REPO:?set REPO to the path of the flashvla repository}"
cd "$REPO" || exit 1
export PATH="/root/miniconda3/envs/flashvla-npu/bin:$PATH"
set +u; source /usr/local/Ascend/ascend-toolkit/set_env.sh; set -u
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/home/data/hf_home
export HF_DATASETS_CACHE=/home/data/flashvla/hf_datasets_cache TMPDIR=/home/data/tmp
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export ASCEND_RT_VISIBLE_DEVICES=7
accelerate launch --num_processes=1 --module flashvla.train --config_path="$CONFIG"
