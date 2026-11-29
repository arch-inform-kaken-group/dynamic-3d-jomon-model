#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

VERSION="${1:-v1}"
EPOCHS="${2:-5}"
ROLLOUT_SEC="${3:-30.0}"
MAX_INSTANCES="${4:-0}"
BATCH_SIZE="${5:-4}"
RUN_TAG="${6:-$(date +%Y%m%d_%H%M%S)}"
OUT_ROOT="${7:-$ROOT_DIR/replay_bundles}"
BUNDLE_DIR="$OUT_ROOT/$RUN_TAG"

RUNNER="python3"
if command -v uv >/dev/null 2>&1; then
  RUNNER="uv run python"
fi

mkdir -p "$BUNDLE_DIR"

echo "=== [1/3] Running Full Model x Dropout x Rollout Train + Eval + Best-Weight Replay Export ==="
$RUNNER "$ROOT_DIR/scripts/export_replay_bundle.py" \
  --version "$VERSION" \
  --epochs "$EPOCHS" \
  --rollout_sec "$ROLLOUT_SEC" \
  --max_instances "$MAX_INSTANCES" \
  --batch_size "$BATCH_SIZE" \
  --out_dir "$BUNDLE_DIR"

echo "=== [2/3] Refreshing latest bundle copy ==="
rm -rf "$OUT_ROOT/latest"
cp -r "$BUNDLE_DIR" "$OUT_ROOT/latest"

echo "=== [3/3] Done ==="
echo "Replay bundle saved at: $BUNDLE_DIR"
echo "Latest bundle at:       $OUT_ROOT/latest"
echo "Launch dashboard with:  $RUNNER -m streamlit run dashboard/app.py"