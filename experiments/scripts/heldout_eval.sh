#!/usr/bin/env bash
# Held-out camera-pose evaluation on 7-Scenes (test split, every 20th frame), which is in neither
# CUT3R's nor our training data. Waits for the download (validationDatasets/downloads/fetch_heldout.sh).
#   experiments/scripts/heldout_eval.sh        Output: loopcut3r_runs/heldout/7scenes.bench
set -uo pipefail
TOP=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
V=$TOP/recurrentTransformer/dataset/disk14tb/validationDatasets
R=/app/recurrentTransformer/dataset/disk14tb/loopcut3r_runs
L=$TOP/recurrentTransformer/dataset/disk14tb/loopcut3r_runs/heldout; mkdir -p "$L"; exec >>"$L/run.log" 2>&1
run () { local name=$1; shift
  docker run --rm --name "$name" --gpus all --ipc host --ulimit memlock=-1 --ulimit stack=67108864 \
    -v "$TOP":/app -w /app/recurrentTransformer/LoopCUT3R -e PYTHONUNBUFFERED=1 "${ENVS[@]}" loopcut3r:latest "$@"; }
ENVS=()
echo "[$(date +%F' '%T)] waiting for 7-Scenes"
until grep -q DONE "$V/downloads/fetch.log" 2>/dev/null; do sleep 60; done
[ -d "$V/7scenes_pose" ] || run heldout_prep python eval/relpose/prepare_7scenes.py --stride ${STRIDE:-20}
ENVS=(-e TASKS=relpose -e POSE_DATASETS=7scenes)
declare -A CK=(
  [CUT3R_looptree]=checkpoints/cut3r_looptree.pth
  [VARPASS_p8]=$R/varpass_bench/varpass_p8.pth
  [DDEC_FTWIDE_K6]=$R/distill_dec/ft_wide_K6/train/decoder_final.pth
  [DDEC_WIN48_K6]=$R/distill_dec/win48_K6/train/decoder_final.pth )
LABELS="CUT3R_looptree VARPASS_p8 DDEC_FTWIDE_K6 DDEC_WIN48_K6"
for l in $LABELS; do
  echo "[$(date +%T)] relpose 7scenes $l"
  run heldout_$l bash tools/eval/run_benchmarks.sh $l ${CK[$l]}
done
B=$L/7scenes.bench; : > "$B"
ENVS=()
run heldout_table python tools/eval/pose_table.py $LABELS --datasets 7scenes 2>&1 | grep -E '^--|^   [A-Z]' >> "$B"
ENVS=(-e DATASETS=7scenes)
run heldout_dist python eval_results/efficiency/rpe_dist.py $LABELS 2>&1 | grep -E '^--|pairs' >> "$B"
run heldout_pos python eval_results/efficiency/pair_position.py $LABELS 2>&1 | grep -E "^==|bucket|frames|of these" >> "$B"
echo "[$(date +%F' '%T)] DONE -> $B"
