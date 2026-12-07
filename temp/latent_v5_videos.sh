#!/usr/bin/env bash
# Re-render the task-grouped comparison clips from the ROUND-5 latents, and say out loud which panels actually
# lifted the cube.
#
#   renders/latent_round5/<task>/r5_align_<ckpt>.mp4   expert replay | searched z | pop-mean z | seq best | seq
#                                                      pop-mean | REWARD-search z | goal z  (expert start state,
#                                                      running align cost burned in)
#   renders/latent_round5/<task>/r5_eval_ep<N>_<ckpt>.mp4
#       ONE CLIP PER HELD-OUT EPISODE (seeds 1000..1004), 6 panels, and every panel label carries the env's own
#       verdict for that episode: "SUCCESS" / "no success" plus the measured lift height and distance to goal.
#       That is what answers "which one actually lifted the box" — the old single eval clip showed only episode
#       0, where almost nothing succeeds on lift.
#   renders/latent_round5/_success_ckpt_v3_<ckpt>_<task>.json
#       machine-readable: which episode indices each method succeeded on.
#
# One python process per clip: MuJoCo's EGL renderer core-dumps after a few create/close cycles inside one
# process. Resumable: an existing clip is skipped, so re-running after a crash only does the missing ones.
set -uo pipefail
cd /home/charles/Robotic-Arm-FB-CPR
export CUDA_VISIBLE_DEVICES=${R5_GPU:-2} MUJOCO_GL=egl OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 WANDB_MODE=disabled
PY=/home/charles/Robotic-Arm-FB-CPR/.venv/bin/python   # absolute: the script cd's into src/ before rendering
TASKS=${TASKS:-"reach lift_center lift_left lift_far_right"}
CKPTS=${CKPTS:-"fb_best fb_latest fbcpr_best fbcpr_latest"}
EPISODES=${EPISODES:-5}
ROOT=/home/charles/Robotic-Arm-FB-CPR
OUT=renders/latent_round5
mkdir -p $ROOT/$OUT $ROOT/logs/latent_search
echo "=== round-5 videos start $(date -u +%FT%TZ) -> $OUT (episodes per cell: $EPISODES)"

cd src || exit 1        # the envs load ../simulation/scene.xml relative to the CWD
n=0; skip=0; fail=0
for t in $TASKS; do
  for c in $CKPTS; do
    for kind in align; do
      out="$ROOT/$OUT/$t/r5_${kind}_$c.mp4"
      if [ -f "$out" ]; then skip=$((skip+1)); continue; fi
      log=../logs/latent_search/v5_vid_${t}_${c}_${kind}.log
      timeout -k 60 -s INT 1200 $PY ../temp/render_latent_search.py --ckpts "$c" --tasks "$t" \
        --snap ckpt_v3 --phase r5_single_align_run1 --seq-phase r5_seq_align_run1 \
        --methods search search_mean_z seq_best seq_mu reward goal \
        --videos "$kind" --prefix r5 --out ../$OUT/$t > "$log" 2>&1
      rc=$?; n=$((n+1))
      [ $rc -ne 0 ] && { fail=$((fail+1)); echo "  rc=$rc $t $c $kind  (see logs/latent_search/v5_vid_${t}_${c}_${kind}.log)"; }
    done
    # ONE process renders all --eval-episodes clips (the script loops the episodes itself); calling it per
    # episode would re-render every episode 5 times.
    if ! ls "$ROOT/$OUT/$t"/r5_eval_ep*_$c.mp4 >/dev/null 2>&1; then
      log=../logs/latent_search/v5_vid_${t}_${c}_eval.log
      timeout -k 60 -s INT 2400 $PY ../temp/render_latent_search.py --ckpts "$c" --tasks "$t" \
        --snap ckpt_v3 --phase r5_single_align_run1 --seq-phase r5_seq_align_run1 \
        --methods search search_mean_z seq_best seq_mu reward goal \
        --videos eval --prefix r5 --eval-episodes $EPISODES --out ../$OUT/$t > "$log" 2>&1
      rc=$?; n=$((n+1))
      [ $rc -ne 0 ] && { fail=$((fail+1)); echo "  rc=$rc $t $c eval  (see logs/latent_search/v5_vid_${t}_${c}_eval.log)"; }
    else
      skip=$((skip+1))
    fi
  done
done
echo "=== done $(date -u +%FT%TZ): $n render processes, $skip clips already present, $fail failures"
cd "$ROOT" || exit 1
for t in $TASKS; do printf '%-16s %s clips %s\n' "$t" "$(ls "$OUT/$t"/*.mp4 2>/dev/null | wc -l)" "$(du -sh "$OUT/$t" 2>/dev/null | cut -f1)"; done
du -sh $OUT; df -h / | tail -1
