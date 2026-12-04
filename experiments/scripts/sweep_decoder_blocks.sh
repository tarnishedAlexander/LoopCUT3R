#!/usr/bin/env bash
# Sweep the number of shared decoder blocks K (distill_decoder.py), same budget
# for every K, then benchmark each with tools/eval/run_benchmarks.sh.
#
#   experiments/scripts/sweep_decoder_blocks.sh [K...]      (default: 1 2 3 4 6)
#
# Env: STEPS (default 8000), EXTRA (more distill_decoder.py flags).
# Restartable: a K whose decoder_final.pth exists is not retrained, a finished
# benchmark is not rerun, and an interrupted run resumes from last.pth.
# Meant to run detached:  systemd-run --user --unit ddec-sweep experiments/scripts/sweep_decoder_blocks.sh
# Results: loopcut3r_runs/distill_dec/sweep_results.txt
set -uo pipefail
KS=("$@"); [ ${#KS[@]} -eq 0 ] && KS=(1 2 3 4 6)
STEPS=${STEPS:-8000}; EXTRA=${EXTRA:-}

TOP=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)   # mounted as /app
OUT_HOST=$TOP/recurrentTransformer/dataset/disk14tb/loopcut3r_runs/distill_dec
OUT=/app/recurrentTransformer/dataset/disk14tb/loopcut3r_runs/distill_dec
RES=$OUT_HOST/sweep_results.txt
mkdir -p "$OUT_HOST"
exec >>"$OUT_HOST/sweep.log" 2>&1

run () {  # run NAME CMD...
  local name=$1; shift
  docker run --rm --name "$name" --gpus all --ipc host --ulimit memlock=-1 --ulimit stack=67108864 \
    -v "$TOP":/app -w /app/recurrentTransformer/LoopCUT3R \
    -e LOOPCUT3R_H5_DIRS=/app/recurrentTransformer/dataset/disk14tb:/app/recurrentTransformer/dataset/diskPool:/app/recurrentTransformer/dataset/disk12tb \
    -e PYTHONUNBUFFERED=1 loopcut3r:latest "$@"
}

for K in "${KS[@]}"; do
  echo "[$(date +%F' '%T)] K=$K: distillation ($STEPS steps)"
  if [ ! -f "$OUT_HOST/K$K/decoder_final.pth" ]; then
    run "ddec_K$K" python experiments/scripts/distill_decoder.py --blocks "$K" --steps "$STEPS" \
      --config experiments/configs/joint_ft_cut3r_vary_bf16.yaml \
      --student ../dataset/disk14tb/loopcut3r_runs/varpass_bench/varpass_p8.pth \
      --cut3r checkpoints/cut3r_looptree.pth --out_dir "$OUT/K$K" --resume $EXTRA \
      > "$OUT_HOST/K$K.out" 2>&1
    sleep 5; find /dev/shm -maxdepth 1 -name 'torch_*' -user "$(id -u)" -delete 2>/dev/null
    if [ ! -f "$OUT_HOST/K$K/decoder_final.pth" ]; then
      echo "[$(date +%T)] K=$K: no decoder_final.pth, skipping its benchmark"; tail -5 "$OUT_HOST/K$K.out"; continue
    fi
  fi
  LABEL=DDEC_K$K
  if [ ! -s "$OUT_HOST/K$K.bench" ]; then
    echo "[$(date +%T)] K=$K: benchmarks"
    run "bench_ddec_k$K" bash tools/eval/run_benchmarks.sh "$LABEL" "$OUT/K$K/decoder_final.pth" 2>&1 \
      | grep -E 'exit=|Abs Rel' | sed -E 's/.*Abs Rel.: ([0-9.]+).*δ < 1.25.: ([0-9.]+).*/  AbsRel \1 d1.25 \2/' \
      > "$OUT_HOST/K$K.bench"
  fi
  { echo "== K=$K  $(grep '^K=' "$OUT_HOST/K$K.out" | head -1)"
    grep "^step $STEPS val" "$OUT_HOST/K$K/log.txt" | tail -1
    cat "$OUT_HOST/K$K.bench" 2>/dev/null; } >> "$RES"
  echo "[$(date +%T)] K=$K done"
done

LABELS=(CUT3R_looptree VARPASS_p8); for K in "${KS[@]}"; do LABELS+=(DDEC_K$K); done
run "ddec_table" python tools/eval/pose_table.py "${LABELS[@]}" 2>&1 | grep -E '^--|^   [A-Z]' >> "$RES"
echo "[$(date +%F' '%T)] SWEEP DONE -> $RES"
