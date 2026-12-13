#!/usr/bin/env bash

# Zero-shot, `photo`, and `photo3d` on another training scene; the val scene stays as in scene.yaml.
# Usage: scripts/overfit_scene.sh <tag> <dl3dv key> <test chunk> [overfit/eval key=value ...]
# Outputs: datasets/rendered/train_<tag>.pt, outputs/{zeroshot,photo,photo3d}_<tag>/ (W&B run = dir name).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-"poetry run python"}
TAG=$1 KEY=$2 CHUNK=$3
shift 3
GT=datasets/scenesplat/$KEY/point_cloud/iteration_30000/point_cloud.ply
RENDERED=datasets/rendered/train_$TAG.pt
SCENE="scene.train.scene_key=$KEY scene.train.gt_ply=$GT scene.train.rendered=$RENDERED"

$PY -m thesis_demo.render_gt_views gt_ply=$GT chunk=/mnt/hdd/depthsplat/datasets/dl3dv/test/$CHUNK scene_key=$KEY out=$RENDERED \
  "context=[100,130]" "target=[105,112,120,125]" "heldout=[108,116,123]"
$PY -m thesis_demo.evaluate $SCENE output_dir=outputs/zeroshot_$TAG "$@"
for run in photo photo3d; do
  $PY -m thesis_demo.overfit run=$run $SCENE output_dir=outputs/${run}_$TAG "$@"
  $PY -m thesis_demo.evaluate run=$run $SCENE output_dir=outputs/${run}_$TAG eval.ckpt=outputs/${run}_$TAG/checkpoints/last.ckpt "$@"
done
