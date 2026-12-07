#!/usr/bin/env bash
# One latent-sequence phase, four checkpoints in parallel. Usage: latent_seq_phase.sh <tag> <n> <iters> <refs>
# (temp/latent_seq_more.sh runs the same two phases back to back; running them side by side is ~2x faster because
# the search is CPU-bound on env stepping now that the actor call is batched - measured 82 s per 792-rollout
# generation with four processes sharing GPU 1.)
set -uo pipefail
cd /home/charles/Robotic-Arm-FB-CPR/src

TAG="$1"; N="$2"; ITERS="$3"; REFS="${4:-2}"
export CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 WANDB_MODE=disabled
PY=../.venv/bin/python
LOGS=../logs/latent_search
echo "=== phase $TAG start $(date -Is) (n=$N iters=$ITERS refs=$REFS)"
pids=()
for c in fb_best fb_latest fbcpr_best fbcpr_latest; do
  timeout -k 60 -s INT 5400 "$PY" latent_search/so101_seq_search.py \
    --ckpt "../logs/latent_search/ckpt_snapshot/$c" \
    --algo lso --seq-steps 60 --ref-episodes "$REFS" --eval-episodes 10 --eval-seed 1000 \
    --n "$N" --iters "$ITERS" --sigma 0.0125 --lr 0.00625 --out "../logs/latent_search/$TAG" \
    > "../logs/latent_search/${TAG}_${c}.log" 2>&1 &
  pids+=($!)
done
i=0
for c in fb_best fb_latest fbcpr_best fbcpr_latest; do
  wait "${pids[$i]}"; echo "  $c rc=$? $(date -Is)"; i=$((i + 1))
done
touch "$LOGS/${TAG}.phase.done"
echo "=== phase $TAG done $(date -Is)"
