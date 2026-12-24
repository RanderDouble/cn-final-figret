#!/usr/bin/env bash
set -euo pipefail

LOCAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REMOTE_ROOT="${XLAB_FIGRET_ROOT:-$(ssh xlab 'printf %s "$HOME"')/cn-final-figret}"
RSYNC_EXCLUDES=(
  --exclude '.venv*'
  --exclude '__pycache__/'
  --exclude '*.pyc'
  --exclude 'benchmarks/linear/predict_cache/'
)

case "${1:-push}" in
  push)
    ssh xlab "mkdir -p '${REMOTE_ROOT}/figret' '${REMOTE_ROOT}/scripts'"
    rsync -az "${RSYNC_EXCLUDES[@]}" "${LOCAL_ROOT}/figret/" "xlab:${REMOTE_ROOT}/figret/"
    rsync -az "${LOCAL_ROOT}/scripts/run_figret_baseline.py" "${LOCAL_ROOT}/scripts/xlab_train_figret.sbatch" \
      "xlab:${REMOTE_ROOT}/scripts/"
    ssh xlab "chmod +x '${REMOTE_ROOT}/scripts/run_figret_baseline.py' '${REMOTE_ROOT}/scripts/xlab_train_figret.sbatch'"
    echo "同步完成: xlab:${REMOTE_ROOT}"
    ;;
  pull)
    mkdir -p "${LOCAL_ROOT}/figret/Model" "${LOCAL_ROOT}/figret/Result" "${LOCAL_ROOT}/results/figret"
    rsync -az "${RSYNC_EXCLUDES[@]}" "xlab:${REMOTE_ROOT}/figret/Model/" "${LOCAL_ROOT}/figret/Model/"
    rsync -az "${RSYNC_EXCLUDES[@]}" "xlab:${REMOTE_ROOT}/figret/Result/" "${LOCAL_ROOT}/figret/Result/"
    rsync -az "${RSYNC_EXCLUDES[@]}" "xlab:${REMOTE_ROOT}/results/figret/" "${LOCAL_ROOT}/results/figret/"
    echo "结果拉取完成: ${LOCAL_ROOT}/results/figret"
    ;;
  *)
    echo "用法: $0 [push|pull]" >&2
    exit 2
    ;;
esac
