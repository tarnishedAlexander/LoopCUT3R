#!/usr/bin/env bash
# VRAM pico y FPS del encoder destilado con pasadas variables (4, 6, 8 y 12
# pasadas) frente a CUT3R, en la GPU de esta maquina.  Las mismas pasadas salen
# de UN solo checkpoint: efficiency.py --num_steps cambia el numero al cargar.
#
# Hace falta:
#   - este repositorio (LoopCUT3R) y el de CUT3R, con el kernel de RoPE
#     compilado en los dos (cada .txt debe decir [rope] cuda)
#   - cut3r_512_dpt_4_64.pth                  (3,0 GB)
#   - loopcut3r_varpass.pth                   (2,1 GB; encoder destilado con
#     4-12 pasadas + decoder, cabezas y memoria de pose de CUT3R)
#
# Uso (ajustar las rutas; OUT por defecto resultados_pasadas_<gpu>):
#   CUT3R_REPO=~/CUT3R LOOP_REPO=~/LoopCUT3R \
#   CUT3R_CKPT=~/pesos/cut3r_512_dpt_4_64.pth LOOP_CKPT=~/pesos/loopcut3r_varpass.pth \
#   bash tools/tesis/medir_pasadas.sh
#
# Si una corrida no cabe en memoria se anota como OOM y sigue.  Mandar la
# carpeta OUT entera.
set -uo pipefail
: "${CUT3R_REPO:?falta CUT3R_REPO}"; : "${LOOP_REPO:?falta LOOP_REPO}"
: "${CUT3R_CKPT:?falta CUT3R_CKPT}"; : "${LOOP_CKPT:?falta LOOP_CKPT}"
CUT3R_REPO=$(realpath "$CUT3R_REPO"); LOOP_REPO=$(realpath "$LOOP_REPO")
CUT3R_CKPT=$(realpath "$CUT3R_CKPT"); LOOP_CKPT=$(realpath "$LOOP_CKPT")
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | grep -o -E '[0-9]{4}' | head -1)
OUT=${OUT:-$PWD/resultados_pasadas_${GPU:-gpu}}; mkdir -p "$OUT"
IMGS="$LOOP_REPO/examples/001"
EF="$LOOP_REPO/tools/eval/efficiency.py"
SIZE=${SIZE:-512}; FR=${FRAMES:-"13 90 300"}

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$OUT/gpu.txt"

python "$EF" --repo "$CUT3R_REPO" --label cut3r --model_path "$CUT3R_CKPT" --img_dir "$IMGS" \
    --size $SIZE --frames $FR --out "$OUT/cut3r_$SIZE.json" 2>&1 | grep -E '^\[|ABORT|Error' | tee "$OUT/cut3r_$SIZE.txt"
for p in 4 6 8 12; do
  python "$EF" --repo "$LOOP_REPO" --label varpass_p$p --model_path "$LOOP_CKPT" --num_steps $p --img_dir "$IMGS" \
      --size $SIZE --frames $FR --out "$OUT/varpass_p${p}_$SIZE.json" 2>&1 | grep -E '^\[|ABORT|Error' | tee "$OUT/varpass_p${p}_$SIZE.txt"
done
echo "=== listo: enviar la carpeta $OUT ==="
