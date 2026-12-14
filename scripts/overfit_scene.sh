#!/usr/bin/env bash

# Zero-shot, `photo`, and `photo3d` on another training scene; the val scene stays as in scene.yaml,
# rendered with the same frames. CONTEXT/TARGET/HELDOUT set the frames (defaults: the 2-view setup below).
# Usage: [CONTEXT=[..]] [TARGET=[..]] [HELDOUT=[..]] scripts/overfit_scene.sh <tag> <dl3dv key> <test chunk> [overfit/eval key=value ...]
# Outputs: datasets/rendered/{train,val}_<tag>.pt, outputs/{zeroshot,photo,photo3d}_<tag>/ (W&B run = dir name).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-"poetry run python"}
TAG=$1 KEY=$2 CHUNK=$3
shift 3
GT=datasets/scenesplat/$KEY/point_cloud/iteration_30000/point_cloud.ply
RENDERED=datasets/rendered/train_$TAG.pt
VAL_RENDERED=datasets/rendered/val_$TAG.pt
SCENE="scene.train.scene_key=$KEY scene.train.gt_ply=$GT scene.train.rendered=$RENDERED scene.val.rendered=$VAL_RENDERED"
FRAMES="context=${CONTEXT:-[100,130]} target=${TARGET:-[105,112,120,125]} heldout=${HELDOUT:-[108,116,123]}"
VAL=$($PY -c "from thesis_demo.model_wrapper import load_cfg; v = load_cfg([]).scene.val; print(v.scene_key, v.gt_ply)")
read -r VAL_KEY VAL_GT <<< "$VAL"

$PY -m thesis_demo.render_gt_views gt_ply=$GT chunk=/mnt/hdd/depthsplat/datasets/dl3dv/test/$CHUNK scene_key=$KEY out=$RENDERED $FRAMES
$PY -m thesis_demo.render_gt_views gt_ply=$VAL_GT chunk=/mnt/hdd/depthsplat/datasets/dl3dv/test/000000.torch scene_key=$VAL_KEY out=$VAL_RENDERED $FRAMES
$PY -m thesis_demo.evaluate $SCENE output_dir=outputs/zeroshot_$TAG "$@"
for run in photo photo3d; do
  $PY -m thesis_demo.overfit run=$run $SCENE output_dir=outputs/${run}_$TAG "$@"
  $PY -m thesis_demo.evaluate run=$run $SCENE output_dir=outputs/${run}_$TAG eval.ckpt=outputs/${run}_$TAG/checkpoints/last.ckpt "$@"
done
