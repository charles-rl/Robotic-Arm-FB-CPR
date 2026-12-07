#!/usr/bin/env bash
# latent_seq_sweep.sh — latent SEQUENCE search (BFM-Track's LSO) on the 4 FB / FB-CPR checkpoints x 6 tasks.
#
#   phase 1  search_seq       upstream defaults (sigma 0.0125, lr 0.00625, beta 1, gamma 0.97) at n=32, iters=24
#   phase 2  search_seq_wide  the same budget with 4x the noise and lr, to check that a flat result is not a
#                             tuning artifact
#
# One process per checkpoint (four concurrent, GPU 1) because each re-evaluates the single-z latents from
# logs/latent_search/search_es on the identical eval episodes, so the seq-vs-single comparison is paired.
# Writes logs/latent_search/seq_sweep.pid at start and seq_sweep.done at exit; reload-safe (setsid-detached).
set -u
NAS=/mnt/idlab-nas/users/charles/robo-arm-fbcpr
ROOT=/home/charles/Robotic-Arm-FB-CPR
LOGD=$ROOT/logs/latent_search
SNAP=$LOGD/ckpt_snapshot
PY=$ROOT/.venv/bin/python
CKPTS="fb_best fb_latest fbcpr_best fbcpr_latest"

mkdir -p "$LOGD"
if [ ! -f "$NAS/.nas_marker" ]; then echo "NAS mount marker missing: $NAS/.nas_marker"; exit 1; fi
for c in $CKPTS; do
  if [ ! -f "$SNAP/$c/model/model.safetensors" ]; then echo "SKIP $c: snapshot missing under $SNAP"; exit 1; fi
done
cd "$ROOT/src" || exit 1
echo $$ > "$LOGD/seq_sweep.pid"

run_phase() {
  local phase=$1; shift
  echo "=== phase $phase start $(date -Is)"
  declare -A pids
  for c in $CKPTS; do
    CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 WANDB_MODE=disabled \
    timeout -k 60 -s INT 5400 "$PY" latent_search/so101_seq_search.py \
      --ckpt ../logs/latent_search/ckpt_snapshot/"$c" \
      --algo lso --n 32 --iters 24 --seq-steps 60 --ref-episodes 2 \
      --eval-episodes 10 --eval-seed 1000 --device cuda \
      --out ../logs/latent_search/"$phase" "$@" \
      > "$LOGD/${phase}_${c}.log" 2>&1 &
    pids[$c]=$!
  done
  local rc
  for c in $CKPTS; do wait "${pids[$c]}"; rc=$?; echo "  $c rc=$rc $(date -Is)"; done
  touch "$LOGD/${phase}.phase.done"
}

run_phase search_seq
run_phase search_seq_wide --sigma 0.05 --lr 0.01
date -Is > "$LOGD/seq_sweep.done"
echo "sweep finished $(date -Is)"
