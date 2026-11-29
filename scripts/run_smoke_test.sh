#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

VERSION="${1:-v1}"
RUN_REAL_ASR="${2:-0}"
RUN_REAL_TRAIN="${3:-0}"
OUT_DIR="${4:-smoke_artifacts/$(date +%Y%m%d_%H%M%S)}"

RUNNER="python"
if command -v uv >/dev/null 2>&1; then
  RUNNER="uv run python"
fi

ASR_FLAG=""
if [ "$RUN_REAL_ASR" = "1" ]; then
  ASR_FLAG="--run_real_asr"
fi

echo "[1/4] Running REAL-DATA smoke test (version=${VERSION}) -> ${OUT_DIR} (and smoke_artifacts/latest)..."
$RUNNER scripts/smoke_test_all.py \
  --version "$VERSION" \
  --out_dir "$OUT_DIR" \
  --max_instances 4 \
  --with_cli_checks \
  $ASR_FLAG

echo "[2/4] Compiling & importing repo modules..."
$RUNNER - <<'PY'
import importlib
import py_compile
from pathlib import Path

targets = [
    "config.py",
    "processing/metadata.py",
    "processing/ingest_gaze.py",
    "processing/geometry_align.py",
    "processing/transcribe_audio.py",
    "processing/test_transcribe.py",
    "dashboard/components.py",
    "dashboard/app.py",
    "models/__init__.py",
    "models/sequence_dataset.py",
    "models/encoders.py",
    "models/baselines.py",
    "models/trajectory_jepa.py",
    "training/__init__.py",
    "training/train_jepa.py",
    "training/eval_horizons.py",
]
for rel in targets:
    p = Path(rel)
    if p.exists():
        py_compile.compile(str(p), doraise=True)

for mod in [
    "config",
    "processing.metadata",
    "processing.ingest_gaze",
    "processing.geometry_align",
    "processing.transcribe_audio",
    "processing.test_transcribe",
    "dashboard.components",
    "models.sequence_dataset",
    "models.encoders",
    "models.baselines",
    "models.trajectory_jepa",
    "training.train_jepa",
    "training.eval_horizons",
]:
    importlib.import_module(mod)

print("All modules compiled and imported cleanly.")
PY

if [ "$RUN_REAL_ASR" = "1" ]; then
  echo "[3/4] Running single-instance real ASR smoke test..."
  $RUNNER -m processing.test_transcribe --version "$VERSION" --row_idx 0 || true
else
  echo "[3/4] Skipping standalone ASR CLI test (pass 1 as 2nd arg to enable)."
fi

if [ "$RUN_REAL_TRAIN" = "1" ]; then
  for m in gru scanpathformer jepa; do
    echo "[4/4] Running 1-epoch real Stage 5 smoke train for model=${m}..."
    $RUNNER -m training.train_jepa \
      --version "$VERSION" \
      --model "$m" \
      --max_epochs 1 \
      --batch_size 16 \
      --num_workers 0 \
      --save_dir "runs/smoke_test"
  done
else
  echo "[4/4] Skipping standalone 1-epoch training CLI (pass 1 as 3rd arg to enable)."
fi

echo "=== Smoke test finished. Open Dashboard -> 'Smoke Test & Combinations Inspector' tab ==="