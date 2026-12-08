#!/usr/bin/env bash
# Phase 2 end to end: Blender shards -> native LongLive shards -> train picasscii.
# Stages run strictly one after another (RAM/VRAM), raw video is deleted once it is encoded.
# Usage: setsid nohup research/run_phase2.sh > "$MELIES_DATA/phase2.log" 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

BLENDER=$MELIES_DATA/raw/blender
stage() { echo "=== $(date '+%F %T') $* ==="; }

if compgen -G "$BLENDER/*" > /dev/null; then
  stage "Blender shards"
  uv run python research/stream_dataset.py "$BLENDER"/* --budget-gb 9 --stride-s 3
  rm -rf "$BLENDER"
fi

stage "Native LongLive shards"
uv run python research/native_dataset.py --count 40 --seed 9 --out val
uv run python research/native_dataset.py --count "${SCENES:-3000}"

stage "Training"
uv run python research/train_picasscii.py --init "$MELIES_DATA/checkpoints/run3-init" \
  --out "$MELIES_DATA/checkpoints/run3" --hours "${HOURS:-10}" --steps "${STEPS:-10000}" \
  --batch 2 --accum 2 --lr 3e-4 --warmup 300 --preview-every 1000
stage "Done"
