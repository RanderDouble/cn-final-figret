#!/usr/bin/env bash
#SBATCH --job-name=figret-baseline
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=112G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail

REMOTE_ROOT=""
if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/scripts/run_figret_baseline.py" ]]; then
  REMOTE_ROOT="${SLURM_SUBMIT_DIR}"
elif [[ "${BASH_SOURCE[0]}" == /* ]]; then
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  if [[ -f "${SCRIPT_DIR}/run_figret_baseline.py" ]]; then
    REMOTE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
  fi
fi
REMOTE_ROOT="${REMOTE_ROOT:-${HOME}/cn-final-figret}"
if [[ -x "${HOME}/nlp-topic3/.venv/bin/python" ]]; then
  PYTHON="${HOME}/nlp-topic3/.venv/bin/python"
  USING_SHARED_ENV=1
else
  PYTHON="${REMOTE_ROOT}/.venv/bin/python"
  USING_SHARED_ENV=0
fi

if [[ ! -x "${PYTHON}" ]]; then
  python3 -m venv --system-site-packages "${REMOTE_ROOT}/.venv"
fi

if ! "${PYTHON}" - <<'PY'
import networkx, scipy, torch, tqdm
assert torch.cuda.is_available(), 'CUDA is unavailable on the allocated node'
print('python', __import__('sys').version)
print('torch', torch.__version__)
print('cuda', torch.cuda.get_device_name(0))
PY
then
  if [[ "${USING_SHARED_ENV}" -eq 1 ]]; then
    echo "${PYTHON} lacks required packages or CUDA support" >&2
    exit 1
  fi
  "${PYTHON}" -m pip install --upgrade networkx scipy tqdm
  "${PYTHON}" - <<'PY'
import torch
assert torch.cuda.is_available(), 'CUDA is unavailable on the allocated node'
print('torch', torch.__version__, torch.cuda.get_device_name(0))
PY
fi

cd "${REMOTE_ROOT}"
exec "${PYTHON}" scripts/run_figret_baseline.py \
  --epochs "${FIGRET_EPOCHS:-3}" \
  --batch_size "${FIGRET_BATCH_SIZE:-32}" \
  --alpha "${FIGRET_ALPHA:-0.03}"
