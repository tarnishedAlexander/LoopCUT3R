#!/usr/bin/env bash
# Long distillation of the chosen K, continuing from the sweep checkpoint, with a
# clip-length curriculum (the sweep trained on 6-frame clips; the shared decoder's
# error grows on longer sequences).  Each stage starts from the previous one's final
# decoder and has its own warmup + cosine schedule.  Restartable (--resume per stage).
#   experiments/scripts/long_decoder_run.sh K [STAGES]
# STAGES: "views:batch:steps:lr ..." (default below).  Then benchmarks the result.
# Output: loopcut3r_runs/distill_dec/long_K$K/{stage*/,long.log,final.bench}
set -uo pipefail
K=$1; STAGES=${2:-"8:2:20000:5e-5 16:1:20000:3e-5 24:1:20000:2e-5"}
TOP=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
D=$TOP/recurrentTransformer/dataset/disk14tb/loopcut3r_runs/distill_dec
O=/app/recurrentTransformer/dataset/disk14tb/loopcut3r_runs/distill_dec
L=$D/long_K$K; mkdir -p "$L"; exec >>"$L/long.log" 2>&1
run () { local name=$1; shift
  docker run --rm --name "$name" --gpus all --ipc host --ulimit memlock=-1 --ulimit stack=67108864 \
    -v "$TOP":/app -w /app/recurrentTransformer/LoopCUT3R \
    -e LOOPCUT3R_H5_DIRS=/app/recurrentTransformer/dataset/disk14tb:/app/recurrentTransformer/dataset/diskPool:/app/recurrentTransformer/dataset/disk12tb \
    -e PYTHONUNBUFFERED=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True loopcut3r:latest "$@"; }
INIT=$O/K$K/decoder_final.pth; i=0
for st in $STAGES; do
  i=$((i+1)); IFS=: read V B N LR <<<"$st"; S=stage${i}_v$V
  if [ ! -f "$L/$S/decoder_final.pth" ]; then
    echo "[$(date +%F' '%T)] $S: views $V batch $B steps $N lr $LR (init $INIT)"
    run "ddec_long_K${K}_$i" python experiments/scripts/distill_decoder.py --blocks "$K" --init_ckpt "$INIT" \
      --config experiments/configs/joint_ft_cut3r_vary_bf16.yaml \
      --student ../dataset/disk14tb/loopcut3r_runs/varpass_bench/varpass_p8.pth --cut3r checkpoints/cut3r_looptree.pth \
      --views "$V" --batch "$B" --steps "$N" --lr "$LR" --warmup 500 --val_views 24 --val_clips 4 --val_every 2000 --workers 4 \
      --out_dir "$O/long_K$K/$S" --resume > "$L/$S.out" 2>&1
    sleep 5; find /dev/shm -maxdepth 1 -name 'torch_*' -user "$(id -u)" -delete 2>/dev/null
    if [ ! -f "$L/$S/decoder_final.pth" ]; then
      echo "[$(date +%T)] $S failed:"; tail -5 "$L/$S.out"; exit 1; fi
  fi
  INIT=$O/long_K$K/$S/decoder_final.pth
done
echo "[$(date +%T)] benchmarks ($INIT)"
run "bench_ddec_long_K$K" bash tools/eval/run_benchmarks.sh "DDEC_LONG_K$K" "$INIT" 2>&1 \
  | grep -E 'exit=|Abs Rel' | sed -E 's/.*Abs Rel.: ([0-9.]+).*δ < 1.25.: ([0-9.]+).*/  AbsRel \1 d1.25 \2/' > "$L/final.bench"
run "ddec_long_table" python tools/eval/pose_table.py CUT3R_looptree VARPASS_p8 DDEC_K$K DDEC_LONG_K$K 2>&1 \
  | grep -E '^--|^   [A-Z]' >> "$L/final.bench"
echo "[$(date +%F' '%T)] LONG RUN DONE -> $L/final.bench"
