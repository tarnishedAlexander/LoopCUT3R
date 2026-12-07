#!/usr/bin/env bash
# Long-clip fine-tune of the wide-gap K=6 decoder: 48-frame clips, truncated BPTT every 24 frames
# (state detached between windows), frame gaps x3, then benchmark. Targets drift after ~frame 32.
#   experiments/scripts/long_window_decoder.sh      Output: loopcut3r_runs/distill_dec/win48_K6/
set -uo pipefail
TOP=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
D=$TOP/recurrentTransformer/dataset/disk14tb/loopcut3r_runs/distill_dec
O=/app/recurrentTransformer/dataset/disk14tb/loopcut3r_runs/distill_dec
L=$D/win48_K6; mkdir -p "$L"; exec >>"$L/run.log" 2>&1
run () { local name=$1; shift
  docker run --rm --name "$name" --gpus all --ipc host --ulimit memlock=-1 --ulimit stack=67108864 \
    -v "$TOP":/app -w /app/recurrentTransformer/LoopCUT3R \
    -e LOOPCUT3R_H5_DIRS=/app/recurrentTransformer/dataset/disk14tb:/app/recurrentTransformer/dataset/diskPool:/app/recurrentTransformer/dataset/disk12tb \
    -e PYTHONUNBUFFERED=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True loopcut3r:latest "$@"; }
echo "[$(date +%F' '%T)] fine-tune (interval x3, 48 views, window 24)"
if [ ! -f "$L/train/decoder_final.pth" ]; then
  run ddec_win48 python experiments/scripts/distill_decoder.py --blocks 6 \
    --init_ckpt $O/ft_wide_K6/train/decoder_final.pth --window ${WINDOW:-24} --interval_scale ${SCALE:-3} \
    --config experiments/configs/joint_ft_cut3r_vary_bf16.yaml \
    --student ../dataset/disk14tb/loopcut3r_runs/varpass_bench/varpass_p8.pth --cut3r checkpoints/cut3r_looptree.pth \
    --views ${VIEWS:-48} --batch 1 --steps ${STEPS:-10000} --lr 2e-5 --warmup 300 --val_views 48 --val_clips 4 --val_every 2000 \
    --workers 4 --out_dir $O/win48_K6/train --resume > "$L/train.out" 2>&1
  sleep 5; find /dev/shm -maxdepth 1 -name 'torch_*' -user "$(id -u)" -delete 2>/dev/null
  [ -f "$L/train/decoder_final.pth" ] || { echo "training failed:"; tail -5 "$L/train.out"; exit 1; }
fi
echo "[$(date +%T)] benchmarks"
run bench_ddec_win48 bash tools/eval/run_benchmarks.sh DDEC_WIN48_K6 $O/win48_K6/train/decoder_final.pth 2>&1 \
  | grep -E 'exit=|Abs Rel' | sed -E 's/.*Abs Rel.: ([0-9.]+).*δ < 1.25.: ([0-9.]+).*/  AbsRel \1 d1.25 \2/' > "$L/final.bench"
run ddec_win_table python tools/eval/pose_table.py CUT3R_looptree VARPASS_p8 DDEC_LONG_K6 DDEC_FTWIDE_K6 DDEC_WIN48_K6 2>&1 | grep -E '^--|^   [A-Z]' >> "$L/final.bench"
run ddec_win_dist python eval_results/efficiency/rpe_dist.py CUT3R_looptree VARPASS_p8 DDEC_LONG_K6 DDEC_FTWIDE_K6 DDEC_WIN48_K6 2>&1 | grep -E '^--|pairs' >> "$L/final.bench"
run ddec_win_pos python eval_results/efficiency/pair_position.py CUT3R_looptree VARPASS_p8 DDEC_FTWIDE_K6 DDEC_WIN48_K6 2>&1 | grep -E "^==|bucket|frames|of these" >> "$L/final.bench"
echo "[$(date +%F' '%T)] DONE -> $L/final.bench"
