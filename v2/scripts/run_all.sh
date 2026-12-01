#!/usr/bin/env bash
# V2.0 master runner on the GPU host. V1 files are never modified.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${QAIB_PYTHON:-/root/autodl-tmp/qenv/bin/python}"
export PYTHONPATH="${ROOT}/v2:${PYTHONPATH:-}"
cd "${ROOT}"

STAGE="${1:-audit}"
echo "[v2] root=${ROOT}"
echo "[v2] python=${PY}"         > "${ROOT}/v2/logs/runner_${STAGE}.log"
"${PY}" -V                      >> "${ROOT}/v2/logs/runner_${STAGE}.log" 2>&1
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader \
                                >> "${ROOT}/v2/logs/runner_${STAGE}.log" 2>&1 || true

"${PY}" "${ROOT}/v2/run_all.py" --stage "${STAGE}" --stop-on-error 2>&1 \
    | tee -a "${ROOT}/v2/logs/runner_${STAGE}.log"

echo "[v2] stage ${STAGE} finished"
