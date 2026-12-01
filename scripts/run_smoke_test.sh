#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

if [ -f "${ROOT_DIR}/.venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "${ROOT_DIR}/.venv/bin/activate"
fi

VERSION="${1:-v1}"
MAX_INSTANCES="${MAX_INSTANCES:-4}"
ROLLOUT_SEC="${ROLLOUT_SEC:-30.0}"
RUN_TAG="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${ROOT_DIR}/smoke_artifacts/${RUN_TAG}"

python -m scripts.smoke_test_all \
  --version "${VERSION}" \
  --out_dir "${OUT_DIR}" \
  --max_instances "${MAX_INSTANCES}" \
  --rollout_sec "${ROLLOUT_SEC}"

ln -sfn "${OUT_DIR}" "${ROOT_DIR}/smoke_artifacts/latest"
echo "Smoke bundle ready: ${OUT_DIR} -> ${ROOT_DIR}/smoke_artifacts/latest"