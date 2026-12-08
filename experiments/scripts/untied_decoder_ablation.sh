#!/usr/bin/env bash
# Is the shared decoder's gap due to weight sharing or to the distillation recipe?
# Same recipe as the K sweep (10k steps, --tf_steps 2500, 6-view clips), two untied 12-block decoders:
#   U12_TIEDINIT   12 untied blocks, init identical to the K=6 shared decoder (block j <- mean of CUT3R j%6, j%6+6)
#                  -> vs DDEC_K6: the only difference is tying the weights
#   U12_CUT3RINIT  12 untied blocks, init = CUT3R's decoder (starts as varpass_p8)
#                  -> can the recipe keep/improve a 12-block decoder?
# Then benchmarks (ScanNet/TUM/Sintel/7-Scenes pose, Sintel/Bonn depth, 7-Scenes/NRGBD recon), with DDEC_K6 as reference.
#   experiments/scripts/untied_decoder_ablation.sh      Output: loopcut3r_runs/distill_dec/untied/summary.txt
set -uo pipefail
TOP=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
D=$TOP/recurrentTransformer/dataset/disk14tb/loopcut3r_runs/distill_dec
O=/app/recurrentTransformer/dataset/disk14tb/loopcut3r_runs/distill_dec
L=$D/untied; mkdir -p "$L"; exec >>"$L/run.log" 2>&1
ENVS=()
run () { local name=$1; shift
  docker run --rm --name "$name" --gpus all --ipc host --ulimit memlock=-1 --ulimit stack=67108864 \
    -v "$TOP":/app -w /app/recurrentTransformer/LoopCUT3R \
    -e LOOPCUT3R_H5_DIRS=/app/recurrentTransformer/dataset/disk14tb:/app/recurrentTransformer/dataset/diskPool:/app/recurrentTransformer/dataset/disk12tb \
    -e PYTHONUNBUFFERED=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "${ENVS[@]}" loopcut3r:latest "$@"; }
recon () { local l=$1 ck=$2   # open3d needs libEGL: installed as root in the throwaway container
  docker run --rm --name "recon_$l" -u 0 --gpus all --ipc host -v "$TOP":/app -w /app/recurrentTransformer/LoopCUT3R \
    -e PYTHONUNBUFFERED=1 loopcut3r:latest bash -c "(apt-get update -qq && DEBIAN_FRONTEND=noninteractive \
    apt-get install -y -qq libegl1 libgl1 libgomp1) >/dev/null 2>&1; python eval/mv_recon/launch.py --weights $ck \
    --output_dir eval_results/mv_recon/$l --model_name ours --size 512; chown -R 1000:1000 eval_results/mv_recon; true"; }
declare -A INIT=([U12_TIEDINIT]="--init_group 6" [U12_CUT3RINIT]="")
for arm in U12_TIEDINIT U12_CUT3RINIT; do
  echo "[$(date +%F' '%T)] $arm: distillation"
  if [ ! -f "$L/$arm/decoder_final.pth" ]; then
    run "ddec_$arm" python experiments/scripts/distill_decoder.py --blocks 12 ${INIT[$arm]} --steps 10000 --tf_steps 2500 \
      --config experiments/configs/joint_ft_cut3r_vary_bf16.yaml \
      --student ../dataset/disk14tb/loopcut3r_runs/varpass_bench/varpass_p8.pth --cut3r checkpoints/cut3r_looptree.pth \
      --workers 4 --out_dir $O/untied/$arm --resume > "$L/$arm.out" 2>&1
    sleep 5; find /dev/shm -maxdepth 1 -name 'torch_*' -user "$(id -u)" -delete 2>/dev/null
    [ -f "$L/$arm/decoder_final.pth" ] || { echo "$arm: training failed"; tail -5 "$L/$arm.out"; continue; }
  fi
  echo "[$(date +%T)] $arm: benchmarks"
  ENVS=(-e "POSE_DATASETS=scannet tum sintel 7scenes")
  run "bench_$arm" bash tools/eval/run_benchmarks.sh DDEC_$arm $O/untied/$arm/decoder_final.pth 2>&1 \
    | grep -E 'exit=|Abs Rel' | sed -E 's/.*Abs Rel.: ([0-9.]+).*δ < 1.25.: ([0-9.]+).*/  AbsRel \1 d1.25 \2/' > "$L/$arm.bench"
  ENVS=()
  recon DDEC_$arm $O/untied/$arm/decoder_final.pth
done
echo "[$(date +%T)] DDEC_K6 reference on the held-out sets"
ENVS=(-e TASKS=relpose -e POSE_DATASETS=7scenes)
run bench_k6_7s bash tools/eval/run_benchmarks.sh DDEC_K6 $O/K6/decoder_final.pth
ENVS=()
recon DDEC_K6 $O/K6/decoder_final.pth
S=$L/summary.txt; : > "$S"
LABELS="CUT3R_looptree VARPASS_p8 DDEC_K6 DDEC_U12_TIEDINIT DDEC_U12_CUT3RINIT"
{ echo "== validation at step 10000 (8 views)"
  echo "DDEC_K6: $(grep 'step 10000 val' $D/K6/log.txt | tail -1)"
  for arm in U12_TIEDINIT U12_CUT3RINIT; do echo "DDEC_$arm: $(grep 'step 10000 val' $L/$arm/log.txt | tail -1)"; done
  echo "== depth (Sintel, Bonn)"; echo "DDEC_K6:"; grep AbsRel $D/K6.bench
  for arm in U12_TIEDINIT U12_CUT3RINIT; do echo "DDEC_$arm:"; grep AbsRel $L/$arm.bench; done; } >> "$S"
run untied_table python tools/eval/pose_table.py $LABELS --datasets scannet tum sintel 7scenes 2>&1 | grep -E '^--|^   [A-Z]' >> "$S"
ENVS=(-e "DATASETS=scannet tum 7scenes")
run untied_dist python eval_results/efficiency/rpe_dist.py $LABELS 2>&1 | grep -E '^--|pairs' >> "$S"
ENVS=()
echo "== recon (mean acc / comp / nc)" >> "$S"
for l in $LABELS; do for d in 7scenes NRGBD; do
  echo "$l $d: $(grep -h '^mean' $TOP/recurrentTransformer/LoopCUT3R/eval_results/mv_recon/$l/$d/logs_all.txt 2>/dev/null | tail -1)" >> "$S"
done; done
echo "[$(date +%F' '%T)] DONE -> $S"
