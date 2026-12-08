#!/usr/bin/env bash
# Probe the free-running distillation phase on a decoder that starts at varpass_p8 quality
# (12 untied blocks = CUT3R's decoder). A sound recipe must not degrade it.
#   experiments/scripts/recipe_probe.sh NAME [distill_decoder flags...]     Output: distill_dec/probe/NAME
set -uo pipefail
NAME=$1; shift
TOP=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
D=$TOP/recurrentTransformer/dataset/disk14tb/loopcut3r_runs/distill_dec/probe
O=/app/recurrentTransformer/dataset/disk14tb/loopcut3r_runs/distill_dec/probe
mkdir -p "$D"
docker run --rm --name "probe_$NAME" --gpus all --ipc host --ulimit memlock=-1 --ulimit stack=67108864 \
  -v "$TOP":/app -w /app/recurrentTransformer/LoopCUT3R \
  -e LOOPCUT3R_H5_DIRS=/app/recurrentTransformer/dataset/disk14tb:/app/recurrentTransformer/dataset/diskPool:/app/recurrentTransformer/dataset/disk12tb \
  -e PYTHONUNBUFFERED=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True loopcut3r:latest \
  python experiments/scripts/distill_decoder.py --blocks 12 --steps 2000 --warmup 100 --val_every 500 \
    --config experiments/configs/joint_ft_cut3r_vary_bf16.yaml \
    --student ../dataset/disk14tb/loopcut3r_runs/varpass_bench/varpass_p8.pth --cut3r checkpoints/cut3r_looptree.pth \
    --workers 3 --out_dir $O/$NAME "$@" > "$D/$NAME.out" 2>&1
echo "[$(date +%F' '%T)] $NAME done" >> "$D/probes.log"
