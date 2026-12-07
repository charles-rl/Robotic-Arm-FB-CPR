#!/usr/bin/env bash
# Passes 2 and 3 of the round-5 videos: the same cells, but the latents produced by the TASK-AWARE costs.
# Pass 1 (temp/latent_v5_videos.sh) used the align phases; the align cost rarely produces a lift, so the clips
# that answer "which one actually lifted the cube" come from these:
#   r5_single_hold_run1 + r5_seq_hold_run1   prefix r5h   (best held-out success: 0.156)
#   r5_single_reward_run1 + r5_seq_reward_run1 prefix r5w (best dense return: +115.5)
# Waits for pass 1 to finish so GPU 2 runs one job at a time.
set -uo pipefail
cd /home/charles/Robotic-Arm-FB-CPR
export CUDA_VISIBLE_DEVICES=${R5_GPU:-2} MUJOCO_GL=egl OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 WANDB_MODE=disabled
PY=/home/charles/Robotic-Arm-FB-CPR/.venv/bin/python
TASKS=${TASKS:-"reach lift_center lift_left lift_far_right"}
CKPTS=${CKPTS:-"fb_best fb_latest fbcpr_best fbcpr_latest"}
EPISODES=${EPISODES:-5}
ROOT=/home/charles/Robotic-Arm-FB-CPR
OUT=renders/latent_round5
mkdir -p $ROOT/$OUT $ROOT/logs/latent_search

while pgrep -f '[l]atent_v5_videos.sh' >/dev/null 2>&1; do sleep 60; done
echo "=== pass 1 finished $(date -u +%FT%TZ); starting the task-aware-cost passes"

cd src || exit 1
for spec in "r5h r5_single_hold_run1 r5_seq_hold_run1" "r5w r5_single_reward_run1 r5_seq_reward_run1"; do
  set -- $spec; pref=$1; single=$2; seqp=$3
  echo "=== $pref from $single + $seqp  $(date -u +%FT%TZ)"
  for t in $TASKS; do
    for c in $CKPTS; do
      if ! ls "$ROOT/$OUT/$t/${pref}_eval_ep"*_$c.mp4 >/dev/null 2>&1; then
        timeout -k 60 -s INT 2400 $PY ../temp/render_latent_search.py --ckpts "$c" --tasks "$t" \
          --snap ckpt_v3 --phase "$single" --seq-phase "$seqp" \
          --methods search search_mean_z seq_best seq_mu reward goal \
          --videos eval --prefix "$pref" --eval-episodes $EPISODES --out ../$OUT/$t \
          > "../logs/latent_search/v5_vid_${t}_${c}_${pref}.log" 2>&1
        rc=$?
        [ $rc -ne 0 ] && echo "  rc=$rc $t $c $pref (see logs/latent_search/v5_vid_${t}_${c}_${pref}.log)"
      fi
    done
  done
  echo "=== $pref done $(date -u +%FT%TZ)"
done
cd "$ROOT" || exit 1
echo "=== all passes done $(date -u +%FT%TZ)"
find $OUT -name '*.mp4' | wc -l
find $OUT -name '_success_*.json' | wc -l
