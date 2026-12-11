#!/bin/bash
# Stage LIBERO-Pro2.0-Eval on .10.
#
#   bash sim_eval/libero_pro/install_eval_service.sh download   # hf-mirror -> .10
#   bash sim_eval/libero_pro/install_eval_service.sh prepare    # verify + extract archives
#   bash sim_eval/libero_pro/install_eval_service.sh install    # py3.8 env + service + client
#
# .10 can reach hf-mirror.com directly; the Mac->.10 link is far too slow for
# the 451MB asset archive.  Set MIRROR to override.
set -euo pipefail

MIRROR=${MIRROR:-https://hf-mirror.com}
HOST=${HOST:?set HOST to <user>@<host> of the LIBERO-Pro server}
KEY=${KEY:-/Users/limou/projects/PI_0p5_FlashVLA/.ssh/id_ed25519_45}
REMOTE=${REMOTE:-/home/data/libero-pro}
SSH=(ssh -i "$KEY" -o UserKnownHostsFile=/tmp/kh_cluster -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15)

download() {
  "${SSH[@]}" "$HOST" bash -s <<EOF
set -euo pipefail
BASE="$MIRROR/datasets/zhouxueyang/LIBERO-Pro2.0-Eval/resolve/main"
ROOT="$REMOTE/download"
mkdir -p "\$ROOT"/{manifests,scripts,docs}
cd "\$ROOT"
for f in evaluation.zip assets.zip evaluation.zip.sha256 assets.zip.sha256 \\
         README.md LICENSE_NOTICE.md release.json \\
         manifests/evaluation_manifest.json manifests/assets_manifest.json \\
         manifests/benchmark_split_v1.json manifests/task_manifest.json \\
         scripts/prepare_evaluation.py scripts/verify_assets.py \\
         docs/evaluation.md docs/simulation_assets.md; do
  mkdir -p "\$(dirname "\$f")"
  curl -sSL --retry 3 -o "\$f" "\$BASE/\$f"
done
sha256sum -c evaluation.zip.sha256
sha256sum -c assets.zip.sha256
EOF
}

prepare() {
  "${SSH[@]}" "$HOST" "cd '$REMOTE/download' && python3 scripts/prepare_evaluation.py \
    --download-dir . --output-dir '$REMOTE/LIBERO-Pro-evaluation' && \
    if [ -d '$REMOTE/LIBERO-Pro-evaluation/LIBERO-Pro-evaluation' ]; then \
      mv '$REMOTE/LIBERO-Pro-evaluation/LIBERO-Pro-evaluation' '$REMOTE/.bundle.tmp' && \
      rmdir '$REMOTE/LIBERO-Pro-evaluation' && \
      mv '$REMOTE/.bundle.tmp' '$REMOTE/LIBERO-Pro-evaluation'; \
    fi"
}

install() {
  "${SSH[@]}" "$HOST" "source /root/miniconda3/etc/profile.d/conda.sh && \
    conda create -y -p '$REMOTE/env' python=3.8.10 && \
    cd '$REMOTE/LIBERO-Pro-evaluation' && \
    bash install.sh '$REMOTE/env' && \
    bash configure.sh '$REMOTE/env' && \
    grep -q NUMBA_DISABLE_JIT server.env || echo NUMBA_DISABLE_JIT=1 >> server.env && \
    bash start.sh && bash healthcheck.sh && \
    /root/miniconda3/envs/flashvla-npu/bin/pip install --no-deps -e '$REMOTE/LIBERO-Pro-evaluation/service-source' && \
    /root/miniconda3/envs/flashvla-npu/bin/pip install 'numpy>=2.0,<2.3'"
}

case "${1:-all}" in
  download) download ;;
  prepare)  prepare ;;
  install)  install ;;
  all)      download; prepare ;;
  *) echo "usage: $0 [download|prepare|install|all]" >&2; exit 2 ;;
esac
