#!/usr/bin/env bash
# Second wave of latent-sequence searches, run after temp/latent_seq_sweep.sh finishes.
#
# Why these two extra phases: the first wave showed that a 60x100 = 6000-parameter search evaluated on 33
# samples/iteration partly FITS ITS OWN ROLLOUT NOISE - the cost printed inside the search (batch of 33
# candidates) is lower than the same z re-scored alone (batch of 1), because the lift env is chaotic. These two
# phases separate "more optimisation" from "more evidence":
#   search_seq_long   iters 64, n 16   -> 4x the optimisation steps, fewer samples per step (more overfitting)
#   search_seq_refs4  4 reference episodes per task instead of 2 -> more evidence per candidate
# Everything else (sigma/lr/beta/gamma, 60 scored steps, 10 eval episodes, eval seed 1000) stays fixed.
set -uo pipefail
cd /home/charles/Robotic-Arm-FB-CPR/src

export CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 WANDB_MODE=disabled
PY=../.venv/bin/python
LOGS=../logs/latent_search

wait_for_sweep() {
  local waited=0
  while [ ! -f "$LOGS/seq_sweep.done" ]; do
    sleep 120
    waited=$((waited + 120))
    if [ "$waited" -ge 7200 ]; then echo "giving up waiting for seq_sweep.done at $(date -Is)" > "$LOGS/seq_more.done"; return 1; fi
  done
}

phase() {
  local tag="$1"; shift
  local pids=() c
  echo "=== phase $tag start $(date -Is)"
  for c in fb_best fb_latest fbcpr_best fbcpr_latest; do
    timeout -k 60 -s INT 5400 "$PY" latent_search/so101_seq_search.py \
      --ckpt "../logs/latent_search/ckpt_snapshot/$c" \
      --algo lso --seq-steps 60 --ref-episodes "$REFS" --eval-episodes 10 --eval-seed 1000 \
      --n "$N" --iters "$ITERS" --sigma 0.0125 --lr 0.00625 --out "../logs/latent_search/$tag" \
      > "../logs/latent_search/${tag}_${c}.log" 2>&1 &
    pids+=($!)
  done
  local i=0
  for c in fb_best fb_latest fbcpr_best fbcpr_latest; do
    wait "${pids[$i]}"; echo "  $c rc=$? $(date -Is)"; i=$((i + 1))
  done
  echo "=== phase $tag done $(date -Is)"
  touch "$LOGS/${tag}.phase.done"
}

echo "seq_more start $(date -Is)" > "$LOGS/seq_more.log"
wait_for_sweep || exit 1
N=16 ITERS=64 REFS=2 phase search_seq_long     >> "$LOGS/seq_more.log" 2>&1
N=32 ITERS=24 REFS=4 phase search_seq_refs4    >> "$LOGS/seq_more.log" 2>&1
echo "seq_more done $(date -Is)" > "$LOGS/seq_more.done"
