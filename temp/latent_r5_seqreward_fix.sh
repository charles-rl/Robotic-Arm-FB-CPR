#!/usr/bin/env bash
# Re-run ONE round-5 phase: r5_seq_reward_run1.
#
# It produced 0 cells: the per-step evaluation aggregated the (n, S) hold arrays with `float(x[0])`, which raised
#   TypeError: only length-1 arrays can be converted to Python scalars
# after every search had already finished (logs/latent_search/r5_seq_reward_run1_fb_best.log). Fixed in
# src/latent_search/so101_seq_search.py (mean over the scored horizon). The search itself ran fine, so this script
# only re-does that phase; everything else from run 1 is kept.
#
# Waits for the live round-5b driver to finish so GPU 2 keeps one job at a time, then runs the phase for the four
# checkpoints in parallel. Usage: temp/latent_r5_seqreward_fix.sh
set -uo pipefail
cd /home/charles/Robotic-Arm-FB-CPR
export CUDA_VISIBLE_DEVICES=${R5_GPU:-2} MUJOCO_GL=egl OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 WANDB_MODE=disabled
PY=/home/charles/Robotic-Arm-FB-CPR/.venv/bin/python
NAS=/mnt/idlab-nas/users/charles/robo-arm-fbcpr
CKPTS="fb_best fb_latest fbcpr_best fbcpr_latest"
TASKS="reach lift_center lift_left lift_far_right"
TAG=r5_seq_reward_run1
cd src || exit 1

while [ ! -f ../logs/latent_search/r5_sweep.done ]; do sleep 120; done
echo "=== $TAG restart $(date -u +%FT%TZ)"
pids=()
for c in $CKPTS; do
  (
    timeout -k 60 -s INT 5400 $PY latent_search/so101_seq_search.py \
      --ckpt ../logs/latent_search/ckpt_v3/$c --tasks $TASKS --expert-dir $NAS/data/expert \
      --ref-episodes 4 --start-from auto --start rewardz --algo lso --n 64 --iters 8 \
      --sigma 0.0125 --lr 0.00625 --beta 1 --gamma 0.97 --objective reward \
      --seq-steps 150 --align-steps 60 --cost-seeds 11,12,13,14 \
      --eval-episodes 30 --eval-seed 1000 --seed 0 --device cuda \
      --single-phase r5_single_align_run1 --out ../logs/latent_search/$TAG \
      >> "../logs/latent_search/${TAG}_$c.log" 2>&1
    echo "$TAG $c rc=$?"
  ) & pids+=($!)
done
wait "${pids[@]}"
echo "=== $TAG cells: $(find ../logs/latent_search/$TAG -name summary.json 2>/dev/null | wc -l)/16  end $(date -u +%FT%TZ)"
