#!/usr/bin/env bash
# Validation rotation/points error vs clip length for distilled decoders (and the
# K=12 CUT3R-decoder reference), to see whether the shared decoder drifts on
# sequences longer than it was trained on.
#   experiments/scripts/decoder_length_test.sh [WAIT_UNIT]
# Waits for systemd user unit WAIT_UNIT (if given) to finish first.
# Results: loopcut3r_runs/distill_dec/length_test/summary.txt
set -uo pipefail
TOP=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
D=$TOP/recurrentTransformer/dataset/disk14tb/loopcut3r_runs/distill_dec
O=/app/recurrentTransformer/dataset/disk14tb/loopcut3r_runs/distill_dec
mkdir -p "$D/length_test"; exec >>"$D/length_test/run.log" 2>&1
[ -n "${1:-}" ] && while systemctl --user is-active --quiet "$1"; do sleep 120; done
VIEWS=${VIEWS:-"8 16 32"}; CLIPS=${CLIPS:-4}
MODELS=(12)
for K in 6 4 3 2 1; do [ -f "$D/K$K/decoder_final.pth" ] && MODELS+=($K); done
for K in "${MODELS[@]}"; do for V in $VIEWS; do
  N=K${K}_v$V; [ -s "$D/length_test/$N/log.txt" ] && grep -q "val" "$D/length_test/$N/log.txt" && continue
  INIT=""; [ "$K" != 12 ] && INIT="--init_ckpt $O/K$K/decoder_final.pth"
  echo "[$(date +%T)] $N"
  docker run --rm --name "dlen_$N" --gpus all --ipc host -v "$TOP":/app -w /app/recurrentTransformer/LoopCUT3R \
    -e LOOPCUT3R_H5_DIRS=/app/recurrentTransformer/dataset/disk14tb:/app/recurrentTransformer/dataset/diskPool:/app/recurrentTransformer/dataset/disk12tb \
    -e PYTHONUNBUFFERED=1 loopcut3r:latest python experiments/scripts/distill_decoder.py --blocks "$K" $INIT --init_only \
    --config experiments/configs/joint_ft_cut3r_vary_bf16.yaml \
    --student ../dataset/disk14tb/loopcut3r_runs/varpass_bench/varpass_p8.pth \
    --cut3r checkpoints/cut3r_looptree.pth --val_views "$V" --val_clips "$CLIPS" --out_dir "$O/length_test/$N" \
    > "$D/length_test/$N.out" 2>&1
done; done
{ echo "model views rot_med rot_mean rot_p90 pts"
  for K in "${MODELS[@]}"; do for V in $VIEWS; do
    l=$(grep "val" "$D/length_test/K${K}_v$V/log.txt" 2>/dev/null | tail -1)
    python3 -c "import ast,sys; d=ast.literal_eval(sys.argv[1].split(' val ',1)[1]); print('K$K', $V, d['rot_med'], d['rot_mean'], d['rot_p90'], d['pts'])" "$l" 2>/dev/null || echo "K$K $V failed"
  done; done; } > "$D/length_test/summary.txt"
echo "[$(date +%F' '%T)] LENGTH TEST DONE"
