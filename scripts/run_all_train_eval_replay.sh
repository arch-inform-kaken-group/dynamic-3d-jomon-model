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
EPOCHS="${EPOCHS:-8}"
ROLLOUT_SEC="${ROLLOUT_SEC:-30.0}"
MAX_INSTANCES="${MAX_INSTANCES:-0}"
BATCH_SIZE="${BATCH_SIZE:-4}"
SLM_MODEL="${SLM_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
RUN_TAG="$(date +%Y%m%d_%H%M%S)"
BUNDLE_DIR="${ROOT_DIR}/replay_bundles/${RUN_TAG}"

python -m scripts.export_replay_bundle \
  --version "${VERSION}" \
  --epochs "${EPOCHS}" \
  --rollout_sec "${ROLLOUT_SEC}" \
  --max_instances "${MAX_INSTANCES}" \
  --batch_size "${BATCH_SIZE}" \
  --slm_model "${SLM_MODEL}" \
  --models scanpathformer_text jepa_text \
  --out_dir "${BUNDLE_DIR}"

for ckpt in "${BUNDLE_DIR}/checkpoints/"*_best.pt; do
  [ -f "${ckpt}" ] || continue
  stem="$(basename "${ckpt}" .pt)"
  python -m training.eval_horizons \
    --checkpoint "${ckpt}" \
    --version "${VERSION}" \
    --batch_size "${BATCH_SIZE}" \
    --out_json "${BUNDLE_DIR}/eval_${stem}.json"
done

rm -rf "${ROOT_DIR}/replay_bundles/latest"
cp -r "${BUNDLE_DIR}" "${ROOT_DIR}/replay_bundles/latest"
echo "Replay bundle & eval reports ready: ${BUNDLE_DIR} -> ${ROOT_DIR}/replay_bundles/latest"