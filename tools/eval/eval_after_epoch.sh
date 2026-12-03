#!/usr/bin/env bash
# Wait for a training run to write checkpoint-<EPOCH>.pth, stop the run, and
# benchmark that checkpoint (tools/eval/run_benchmarks.sh) on the freed GPU.
#
#   tools/eval/eval_after_epoch.sh RUN CONTAINER LABEL [EPOCH] [TABLE_LABELS...]
#
#   RUN        run directory name under dataset/disk14tb/loopcut3r_runs
#   CONTAINER  docker container of the training run (stopped once the checkpoint exists)
#   LABEL      results label for run_benchmarks.sh
#   EPOCH      checkpoint to evaluate (default 1)
#   TABLE_LABELS  labels to compare in pose_table.py (default: CUT3R_looptree LABEL)
#
# Meant to run detached from any interactive session, e.g.
#   systemd-run --user --unit eval-x tools/eval/eval_after_epoch.sh ...
# Results: loopcut3r_runs/varpass_bench/<label>_results.txt
set -uo pipefail

RUN=${1:?RUN}; CONTAINER=${2:?CONTAINER}; LABEL=${3:?LABEL}; EPOCH=${4:-1}
shift $(( $# < 4 ? $# : 4 ))
TABLE=("$@"); [ ${#TABLE[@]} -eq 0 ] && TABLE=(CUT3R_looptree "$LABEL")

TOP=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)   # mounted as /app
RUNS_HOST=$TOP/recurrentTransformer/dataset/disk14tb/loopcut3r_runs
RUNS=/app/recurrentTransformer/dataset/disk14tb/loopcut3r_runs
CKPT=$RUNS_HOST/$RUN/checkpoints/checkpoint-$EPOCH.pth
OUT=$RUNS_HOST/varpass_bench/${LABEL,,}_results.txt
LOG=$RUNS_HOST/varpass_bench/${LABEL,,}_waiter.log
exec >>"$LOG" 2>&1
echo "[$(date +%F' '%T)] waiting for $CKPT"

until [ -f "$CKPT" ] && [ $(( $(date +%s) - $(stat -c %Y "$CKPT") )) -gt 120 ]; do
  if ! docker ps -q --filter "name=^${CONTAINER}$" | grep -q .; then
    # A run whose last epoch is EPOCH exits on its own right after saving it.
    if [ -f "$CKPT" ]; then echo "[$(date +%T)] $CONTAINER exited after writing $CKPT"; break; fi
    echo "[$(date +%T)] $CONTAINER is not running and $CKPT does not exist: nothing to evaluate"
    tail -5 "$RUNS_HOST/$RUN/train.out"
    exit 1
  fi
  sleep 60
done
echo "[$(date +%T)] checkpoint ready; stopping $CONTAINER"
docker stop "$CONTAINER" >/dev/null
# Killed dataloader workers leave their tensors in /dev/shm (--ipc host).
sleep 5; find /dev/shm -maxdepth 1 -name 'torch_*' -user "$(id -u)" -delete 2>/dev/null

docker run --rm --name "bench_${LABEL,,}" --gpus all --ipc host --ulimit memlock=-1 \
  --ulimit stack=67108864 -v "$TOP":/app -w /app/recurrentTransformer/LoopCUT3R loopcut3r:latest bash -c "
python - <<'EOF'
import torch
ck = torch.load('$RUNS/$RUN/checkpoints/checkpoint-$EPOCH.pth', map_location='cpu', weights_only=False)
torch.save({'model': ck['model'], 'args': ck['args'], 'epoch': ck.get('epoch')}, '$RUNS/varpass_bench/${LABEL,,}.pth')
EOF
bash tools/eval/run_benchmarks.sh $LABEL $RUNS/varpass_bench/${LABEL,,}.pth 2>&1 | grep -E 'exit=|Abs Rel' | sed -E 's/.*Abs Rel.: ([0-9.]+).*δ < 1.25.: ([0-9.]+).*/  AbsRel \1 d1.25 \2/'
python tools/eval/pose_table.py ${TABLE[*]} 2>&1 | grep -E '^--|^   [A-Z]'
" 2>&1 | grep -v -E "CUDA|NVIDIA|icense|Container|docs|^=+$|^$" | tee "$OUT"
echo "[$(date +%T)] EVAL DONE -> $OUT"
