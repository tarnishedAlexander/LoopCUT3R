#!/usr/bin/env bash
# FTWIDE schedule rerun with the fixed free-running lr: does longer training close the
# shared decoder's gap to the untied one (E13)?
#   start   : the 10k-step fixed-recipe decoder (frlr_K6, or frlr_U12 with BLOCKS="12 --init_group 6")
#   stages  : clip curriculum 8/16/24 views x 20k steps (as long_decoder_run.sh), then the
#             wide-gap fine-tune (interval x3, 16 views, 25k steps, as ft_wide_decoder.sh)
#   change  : every stage is free-running at --fr_lr (default 1e-5) instead of 5e-5/3e-5/2e-5/2e-5
# Then benchmarks (ScanNet/TUM/Sintel/7-Scenes pose, Sintel/Bonn depth, 7-Scenes/NRGBD recon).
#   experiments/scripts/long_fixed_decoder.sh [TAG]      TAG=K6 (default) or U12
# Output: loopcut3r_runs/distill_dec/longfix_$TAG/{stage*/,run.log,summary.txt}.  Restartable.
set -uo pipefail
TAG=${1:-K6}; FR=${FR_LR:-1e-5}
case $TAG in K6) BLOCKS="6" ;; U12) BLOCKS="12 --init_group 6" ;; *) echo "TAG K6|U12"; exit 1 ;; esac
TOP=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
D=$TOP/recurrentTransformer/dataset/disk14tb/loopcut3r_runs/distill_dec
O=/app/recurrentTransformer/dataset/disk14tb/loopcut3r_runs/distill_dec
L=$D/longfix_$TAG; mkdir -p "$L"; exec >>"$L/run.log" 2>&1
LABEL=DDEC_LONGFIX_$TAG
ENVS=()
run () { local name=$1; shift
  docker run --rm --name "$name" --gpus all --ipc host --ulimit memlock=-1 --ulimit stack=67108864 \
    -v "$TOP":/app -w /app/recurrentTransformer/LoopCUT3R \
    -e LOOPCUT3R_H5_DIRS=/app/recurrentTransformer/dataset/disk14tb:/app/recurrentTransformer/dataset/diskPool:/app/recurrentTransformer/dataset/disk12tb \
    -e PYTHONUNBUFFERED=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "${ENVS[@]}" loopcut3r:latest "$@"; }
INIT=$O/frlr_$TAG/train/decoder_final.pth; i=0
# views:batch:steps:interval_scale
for st in 8:2:20000:1 16:1:20000:1 24:1:20000:1 16:1:25000:3; do
  i=$((i+1)); IFS=: read V B N SC <<<"$st"; S=stage${i}_v${V}_x$SC
  if [ ! -f "$L/$S/decoder_final.pth" ]; then
    echo "[$(date +%F' '%T)] $S: views $V batch $B steps $N interval x$SC fr_lr $FR (init $INIT)"
    run "ddec_longfix_${TAG}_$i" python experiments/scripts/distill_decoder.py --blocks $BLOCKS --init_ckpt "$INIT" \
      --config experiments/configs/joint_ft_cut3r_vary_bf16.yaml \
      --student ../dataset/disk14tb/loopcut3r_runs/varpass_bench/varpass_p8.pth --cut3r checkpoints/cut3r_looptree.pth \
      --views "$V" --batch "$B" --steps "$N" --interval_scale "$SC" --lr "$FR" --fr_lr "$FR" \
      --val_views 24 --val_clips 4 --val_every 2500 --workers 4 \
      --out_dir "$O/longfix_$TAG/$S" --resume > "$L/$S.out" 2>&1
    sleep 5; find /dev/shm -maxdepth 1 -name 'torch_*' -user "$(id -u)" -delete 2>/dev/null
    [ -f "$L/$S/decoder_final.pth" ] || { echo "[$(date +%T)] $S failed:"; tail -5 "$L/$S.out"; exit 1; }
  fi
  INIT=$O/longfix_$TAG/$S/decoder_final.pth
done
echo "[$(date +%T)] benchmarks ($INIT)"
ENVS=(-e "POSE_DATASETS=scannet tum sintel 7scenes")
run "bench_longfix_$TAG" bash tools/eval/run_benchmarks.sh $LABEL "$INIT" 2>&1 \
  | grep -E 'exit=|Abs Rel' | sed -E 's/.*Abs Rel.: ([0-9.]+).*δ < 1.25.: ([0-9.]+).*/  AbsRel \1 d1.25 \2/' > "$L/bench"
ENVS=()
docker run --rm --name "recon_longfix_$TAG" -u 0 --gpus all --ipc host -v "$TOP":/app -w /app/recurrentTransformer/LoopCUT3R \
  -e PYTHONUNBUFFERED=1 loopcut3r:latest bash -c "(apt-get update -qq && DEBIAN_FRONTEND=noninteractive \
  apt-get install -y -qq libegl1 libgl1 libgomp1) >/dev/null 2>&1; python eval/mv_recon/launch.py \
  --weights $INIT --output_dir eval_results/mv_recon/$LABEL --model_name ours --size 512; \
  chown -R 1000:1000 eval_results/mv_recon; true"
S=$L/summary.txt; : > "$S"
LABELS="CUT3R_looptree VARPASS_p8 DDEC_FRLR_K6 DDEC_FRLR_U12 DDEC_FTWIDE_K6 $( [ $TAG = K6 ] || echo DDEC_LONGFIX_K6 ) $LABEL"
{ echo "== validation per stage (24 views)"
  for d in "$D/longfix_$TAG"/stage*/; do echo "$(basename $d):"; grep -E '^step [0-9]+ val' "$d/log.txt" | tail -2; done
  echo "== depth (Sintel, Bonn)"; echo "$LABEL:"; grep AbsRel "$L/bench"; } >> "$S"
run "longfix_table_$TAG" python tools/eval/pose_table.py $LABELS --datasets scannet tum sintel 7scenes 2>&1 | grep -E '^--|^   [A-Z]' >> "$S"
ENVS=(-e "DATASETS=scannet tum 7scenes")
run "longfix_dist_$TAG" python eval_results/efficiency/rpe_dist.py $LABELS 2>&1 | grep -E '^--|pairs' >> "$S"
ENVS=()
echo "== recon (mean acc / comp / nc)" >> "$S"
for l in $LABELS; do for d in 7scenes NRGBD; do
  echo "$l $d: $(grep -h '^mean' $TOP/recurrentTransformer/LoopCUT3R/eval_results/mv_recon/$l/$d/logs_all.txt 2>/dev/null | tail -1)" >> "$S"
done; done
echo "[$(date +%F' '%T)] DONE -> $S"
