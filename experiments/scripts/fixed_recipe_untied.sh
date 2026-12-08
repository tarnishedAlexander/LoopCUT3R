#!/usr/bin/env bash
# Untied 12-block decoder (init identical to K=6: block j <- mean of CUT3R j%6, j%6+6), fixed recipe (--fr_lr),
# vs DDEC_FRLR_K6 (same init + recipe, weights tied): the controlled shared-vs-standard decoder comparison.
#   experiments/scripts/fixed_recipe_untied.sh   Output: loopcut3r_runs/distill_dec/frlr_U12/summary.txt
set -uo pipefail
TOP=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
D=$TOP/recurrentTransformer/dataset/disk14tb/loopcut3r_runs/distill_dec
O=/app/recurrentTransformer/dataset/disk14tb/loopcut3r_runs/distill_dec
L=$D/frlr_U12; mkdir -p "$L"; exec >>"$L/run.log" 2>&1
ENVS=()
run () { local name=$1; shift
  docker run --rm --name "$name" --gpus all --ipc host --ulimit memlock=-1 --ulimit stack=67108864 \
    -v "$TOP":/app -w /app/recurrentTransformer/LoopCUT3R \
    -e LOOPCUT3R_H5_DIRS=/app/recurrentTransformer/dataset/disk14tb:/app/recurrentTransformer/dataset/diskPool:/app/recurrentTransformer/dataset/disk12tb \
    -e PYTHONUNBUFFERED=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "${ENVS[@]}" loopcut3r:latest "$@"; }
echo "[$(date +%F' '%T)] distillation"
if [ ! -f "$L/train/decoder_final.pth" ]; then
  run ddec_frlr_u12 python experiments/scripts/distill_decoder.py --blocks 12 --init_group 6 --steps 10000 --tf_steps 2500 --fr_lr ${FR_LR:-1e-5} \
    --config experiments/configs/joint_ft_cut3r_vary_bf16.yaml \
    --student ../dataset/disk14tb/loopcut3r_runs/varpass_bench/varpass_p8.pth --cut3r checkpoints/cut3r_looptree.pth \
    --workers 4 --out_dir $O/frlr_U12/train --resume > "$L/train.out" 2>&1
  sleep 5; find /dev/shm -maxdepth 1 -name 'torch_*' -user "$(id -u)" -delete 2>/dev/null
  [ -f "$L/train/decoder_final.pth" ] || { echo "training failed"; tail -5 "$L/train.out"; exit 1; }
fi
echo "[$(date +%T)] benchmarks"
ENVS=(-e "POSE_DATASETS=scannet tum sintel 7scenes")
run bench_frlr_u12 bash tools/eval/run_benchmarks.sh DDEC_FRLR_U12 $O/frlr_U12/train/decoder_final.pth 2>&1 \
  | grep -E 'exit=|Abs Rel' | sed -E 's/.*Abs Rel.: ([0-9.]+).*δ < 1.25.: ([0-9.]+).*/  AbsRel \1 d1.25 \2/' > "$L/bench"
ENVS=()
docker run --rm --name recon_frlr_u12 -u 0 --gpus all --ipc host -v "$TOP":/app -w /app/recurrentTransformer/LoopCUT3R \
  -e PYTHONUNBUFFERED=1 loopcut3r:latest bash -c "(apt-get update -qq && DEBIAN_FRONTEND=noninteractive \
  apt-get install -y -qq libegl1 libgl1 libgomp1) >/dev/null 2>&1; python eval/mv_recon/launch.py \
  --weights $O/frlr_U12/train/decoder_final.pth --output_dir eval_results/mv_recon/DDEC_FRLR_U12 --model_name ours --size 512; \
  chown -R 1000:1000 eval_results/mv_recon; true"
S=$L/summary.txt; : > "$S"
LABELS="CUT3R_looptree VARPASS_p8 DDEC_U12_TIEDINIT DDEC_FRLR_K6 DDEC_FRLR_U12 DDEC_FTWIDE_K6"
{ echo "== validation (8 views)"; echo "DDEC_FRLR_K6:"; grep -E "^step [0-9]+000 val" $D/frlr_K6/train/log.txt
  echo "DDEC_FRLR_U12:"; grep -E '^step [0-9]+000 val' $L/train/log.txt
  echo "== depth (Sintel, Bonn)"; echo "DDEC_FRLR_K6:"; grep AbsRel $D/frlr_K6/bench; echo "DDEC_FRLR_U12:"; grep AbsRel $L/bench; } >> "$S"
run frlr_table python tools/eval/pose_table.py $LABELS --datasets scannet tum sintel 7scenes 2>&1 | grep -E '^--|^   [A-Z]' >> "$S"
ENVS=(-e "DATASETS=scannet tum 7scenes")
run frlr_dist python eval_results/efficiency/rpe_dist.py $LABELS 2>&1 | grep -E '^--|pairs' >> "$S"
ENVS=()
echo "== recon (mean acc / comp / nc)" >> "$S"
for l in $LABELS; do for d in 7scenes NRGBD; do
  echo "$l $d: $(grep -h '^mean' $TOP/recurrentTransformer/LoopCUT3R/eval_results/mv_recon/$l/$d/logs_all.txt 2>/dev/null | tail -1)" >> "$S"
done; done
echo "[$(date +%F' '%T)] DONE -> $S"
