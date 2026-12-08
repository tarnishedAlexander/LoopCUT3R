#!/usr/bin/env bash
# Held-out 3D reconstruction, CUT3R's protocol (eval/mv_recon: 7-Scenes kf_every 200, Neural RGBD kf_every 500;
# accuracy / completeness / normal consistency). Runs after heldout_eval.sh finishes.
#   experiments/scripts/heldout_recon.sh       Output: loopcut3r_runs/heldout/recon.bench
set -uo pipefail
TOP=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
R=/app/recurrentTransformer/dataset/disk14tb/loopcut3r_runs
L=$TOP/recurrentTransformer/dataset/disk14tb/loopcut3r_runs/heldout; mkdir -p "$L"; exec >>"$L/recon.log" 2>&1
# open3d needs libEGL/libGL, missing from the image: install them in the throwaway container (root), chown after.
run () { local name=$1; shift
  docker run --rm --name "$name" -u 0 --gpus all --ipc host --ulimit memlock=-1 --ulimit stack=67108864 \
    -v "$TOP":/app -w /app/recurrentTransformer/LoopCUT3R -e PYTHONUNBUFFERED=1 loopcut3r:latest bash -c \
    "(apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libegl1 libgl1 libgomp1) >/dev/null 2>&1; $*; chown -R 1000:1000 eval_results/mv_recon data/7scenes 2>/dev/null; true"; }
echo "[$(date +%F' '%T)] waiting for heldout_eval"
until grep -q DONE "$L/run.log" 2>/dev/null; do sleep 60; done
run recon_prep python eval/mv_recon/prepare_7scenes_depth.py --every 20
declare -A CK=(
  [CUT3R_looptree]=checkpoints/cut3r_looptree.pth
  [VARPASS_p8]=$R/varpass_bench/varpass_p8.pth
  [DDEC_FTWIDE_K6]=$R/distill_dec/ft_wide_K6/train/decoder_final.pth
  [DDEC_WIN48_K6]=$R/distill_dec/win48_K6/train/decoder_final.pth )
B=$L/recon.bench; : > "$B"
for l in CUT3R_looptree VARPASS_p8 DDEC_FTWIDE_K6 DDEC_WIN48_K6; do
  echo "[$(date +%T)] mv_recon $l"
  run recon_$l python eval/mv_recon/launch.py --weights ${CK[$l]} --output_dir eval_results/mv_recon/$l --model_name ours --size 512
  for d in 7scenes NRGBD; do
    echo "$l $d: $(grep -h "^mean" $TOP/recurrentTransformer/LoopCUT3R/eval_results/mv_recon/$l/$d/logs_all.txt 2>/dev/null | tail -1)" >> "$B"
  done
done
echo "[$(date +%F' '%T)] DONE -> $B"
