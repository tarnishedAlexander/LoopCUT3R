#!/usr/bin/env bash
# Mixed long/short-clip stage (E18 follow-up): LONGWIN fixed the accumulated ScanNet drift but lost TUM
# (5.35 -> 9.02, early-frame failures) and 7-Scenes recon.  Same stage, but every 2nd step replays a
# 16-frame clip (gaps x3 = LONGFIX's last stage, where TUM was good) to keep short-sequence quality.
#   start   : the long fixed-lr decoder (longfix_$TAG, stage 4), as LONGWIN
#   training: alternating 48-frame (truncated BPTT window 24) and 16-frame clips, gaps x3, 14k steps
#             (7k long + 7k short), free-running at --fr_lr 1e-5
# Then benchmarks, failing-pair positions and the drift probe, as long_window_fixed.sh.
#   experiments/scripts/long_window_mixed.sh [TAG]      TAG=K6 (default) or U12
# Output: loopcut3r_runs/distill_dec/longmix_$TAG/{train/,run.log,summary.txt}.  Restartable.
set -uo pipefail
TAG=${1:-K6}; FR=${FR_LR:-1e-5}
case $TAG in K6) BLOCKS="6" ;; U12) BLOCKS="12 --init_group 6" ;; *) echo "TAG K6|U12"; exit 1 ;; esac
TOP=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
D=$TOP/recurrentTransformer/dataset/disk14tb/loopcut3r_runs/distill_dec
O=/app/recurrentTransformer/dataset/disk14tb/loopcut3r_runs/distill_dec
L=$D/longmix_$TAG; mkdir -p "$L"; exec >>"$L/run.log" 2>&1
LABEL=DDEC_LONGMIX_$TAG
ENVS=()
run () { local name=$1; shift
  docker run --rm --name "$name" --gpus all --ipc host --ulimit memlock=-1 --ulimit stack=67108864 \
    -v "$TOP":/app -w /app/recurrentTransformer/LoopCUT3R \
    -e LOOPCUT3R_H5_DIRS=/app/recurrentTransformer/dataset/disk14tb:/app/recurrentTransformer/dataset/diskPool:/app/recurrentTransformer/dataset/disk12tb \
    -e PYTHONUNBUFFERED=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "${ENVS[@]}" loopcut3r:latest "$@"; }
INIT=$O/longfix_$TAG/stage4_v16_x3/decoder_final.pth
FINAL=$O/longmix_$TAG/train/decoder_final.pth
if [ ! -f "$L/train/decoder_final.pth" ]; then
  echo "[$(date +%F' '%T)] training: 48 views (window 24) alternating with 16, interval x3, fr_lr $FR, ${STEPS:-14000} steps (init $INIT)"
  run "ddec_longmix_$TAG" python experiments/scripts/distill_decoder.py --blocks $BLOCKS --init_ckpt "$INIT" \
    --config experiments/configs/joint_ft_cut3r_vary_bf16.yaml \
    --student ../dataset/disk14tb/loopcut3r_runs/varpass_bench/varpass_p8.pth --cut3r checkpoints/cut3r_looptree.pth \
    --views 48 --window 24 --batch 1 --steps ${STEPS:-14000} --interval_scale 3 --lr "$FR" --fr_lr "$FR" \
    --val_views 48 --val_clips 4 --val_every 2500 --workers 4 --mix_views 16 --mix_every 2 --mix_workers 2 \
    --out_dir "$O/longmix_$TAG/train" --resume > "$L/train.out" 2>&1
  sleep 5; find /dev/shm -maxdepth 1 -name 'torch_*' -user "$(id -u)" -delete 2>/dev/null
  [ -f "$L/train/decoder_final.pth" ] || { echo "[$(date +%T)] training failed:"; tail -5 "$L/train.out"; exit 1; }
fi
echo "[$(date +%T)] benchmarks ($FINAL)"
ENVS=(-e "POSE_DATASETS=scannet tum sintel 7scenes")
run "bench_longmix_$TAG" bash tools/eval/run_benchmarks.sh $LABEL "$FINAL" 2>&1 \
  | grep -E 'exit=|Abs Rel' | sed -E 's/.*Abs Rel.: ([0-9.]+).*δ < 1.25.: ([0-9.]+).*/  AbsRel \1 d1.25 \2/' > "$L/bench"
ENVS=()
docker run --rm --name "recon_longmix_$TAG" -u 0 --gpus all --ipc host -v "$TOP":/app -w /app/recurrentTransformer/LoopCUT3R \
  -e PYTHONUNBUFFERED=1 loopcut3r:latest bash -c "(apt-get update -qq && DEBIAN_FRONTEND=noninteractive \
  apt-get install -y -qq libegl1 libgl1 libgomp1) >/dev/null 2>&1; python eval/mv_recon/launch.py \
  --weights $FINAL --output_dir eval_results/mv_recon/$LABEL --model_name ours --size 512; \
  chown -R 1000:1000 eval_results/mv_recon; true"
S=$L/summary.txt; : > "$S"
LABELS="CUT3R_looptree VARPASS_p8 DDEC_LONGFIX_K6 DDEC_LONGWIN_K6 $( [ $TAG = K6 ] || echo DDEC_LONGFIX_U12 DDEC_LONGMIX_K6 ) $LABEL"
{ echo "== validation (48 views; step 0 = the longfix_$TAG start point)"
  grep -E '^step [0-9]+ val' "$L/train/log.txt"
  echo "== depth (Sintel, Bonn)"; echo "$LABEL:"; grep AbsRel "$L/bench"; } >> "$S"
run "longmix_table_$TAG" python tools/eval/pose_table.py $LABELS --datasets scannet tum sintel 7scenes 2>&1 | grep -E '^--|^   [A-Z]' >> "$S"
ENVS=(-e "DATASETS=scannet tum 7scenes")
run "longmix_dist_$TAG" python eval_results/efficiency/rpe_dist.py $LABELS 2>&1 | grep -E '^--|pairs' >> "$S"
ENVS=()
echo "== ScanNet failing pairs by frame position" >> "$S"
run "longmix_pos_$TAG" python eval_results/efficiency/pair_position.py CUT3R_looptree VARPASS_p8 DDEC_LONGFIX_K6 DDEC_LONGWIN_K6 $LABEL 2>&1 \
  | grep -E "^==|bucket|frames|of these" >> "$S"
echo "== recon (mean acc / comp / nc)" >> "$S"
for l in $LABELS; do for d in 7scenes NRGBD; do
  echo "$l $d: $(grep -h '^mean' $TOP/recurrentTransformer/LoopCUT3R/eval_results/mv_recon/$l/$d/logs_all.txt 2>/dev/null | tail -1)" >> "$S"
done; done
echo "[$(date +%F' '%T)] DONE -> $S"
echo "== drift probe (free vs CUT3R-state-forced, ScanNet)" >> "$S"
run "longmix_probe_$TAG" python experiments/scripts/drift_probe.py "$FINAL" LONGMIX_$TAG 2>&1 | grep -E '^==|^scene' >> "$S"
echo "[$(date +%F' '%T)] PROBE DONE"
