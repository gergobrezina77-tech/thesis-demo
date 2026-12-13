#!/usr/bin/env bash

# Render both GT scenes, score the zero-shot model, overfit `photo` and `photo3d`, score both.
# Usage: scripts/overfit_pipeline.sh [overfit/eval key=value ...]   (PYTHON overrides the interpreter)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-"poetry run python"}
CHUNKS=/mnt/hdd/depthsplat/datasets/dl3dv/test
FRAMES="context=[100,130] target=[105,112,120,125] heldout=[108,116,123]"

render() {
  $PY -m thesis_demo.render_gt_views gt_ply="$($PY -c "from thesis_demo.model_wrapper import load_cfg; print(load_cfg([]).scene.$1.gt_ply)")" \
    chunk="$CHUNKS/$2" scene_key="$3" out="datasets/rendered/$1.pt" $FRAMES
}
render train 000047.torch ff592398657b3dfe94153332861985194a3e3c9d199c4a3a27a0ce4038e81ade
render val 000000.torch 032dee9fb0a8bc1b90871dc5fe950080d0bcd3caf166447f44e60ca50ac04ec7

$PY -m thesis_demo.evaluate output_dir=outputs/zeroshot "$@"
for run in photo photo3d; do
  $PY -m thesis_demo.overfit run=$run "$@"
  $PY -m thesis_demo.evaluate run=$run eval.ckpt=outputs/$run/checkpoints/last.ckpt "$@"
done
