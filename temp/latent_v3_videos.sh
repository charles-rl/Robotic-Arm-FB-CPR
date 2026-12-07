#!/usr/bin/env bash
# Task-grouped video comparison, round 3: re-render the same clips from the CURRENT checkpoints and put them at
# the same paths as round 2, per the operator's request ("just overwrite the rendered videos with these new
# checkpoints"). The round-2 clips are moved to renders/latent_round2_videos/<task>/ first, so nothing is
# destroyed and the skip-if-exists guard below does not silently skip the work.
#
#   renders/latent_by_task/<task>/v2_{align,eval}_<ckpt>.mp4   <- now the ckpt_v3 weights
#   renders/latent_by_task/<task>/v1_{align,eval}_<ckpt>.mp4   <- unchanged (round-1 weights)
#
# align view: expert replay | single-z LATENT SEARCH | its population mean | SEQ SEARCH best | its population
# mean | REWARD SEARCH z | goal_inference z (7 panels, expert-start state restored, running align cost burned
# in).  eval view: the same latents on the standard seeded protocol the dense numbers come from (6 panels).
#
# One python process per clip: MuJoCo's EGL renderer core-dumps after a few create/close cycles inside one
# process (measured: renderers 0-3 fine, the 4th segfaults).
set -uo pipefail
cd /home/charles/Robotic-Arm-FB-CPR
# GPU 2: the operator asked that this work share the repo's own training GPU rather than a teammate's.
export CUDA_VISIBLE_DEVICES=2 MUJOCO_GL=egl OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 WANDB_MODE=disabled
PY=/home/charles/Robotic-Arm-FB-CPR/.venv/bin/python   # absolute: the script cd's into src/ before rendering
TASKS=${TASKS:-"reach lift_center lift_left lift_right lift_far_left lift_far_right"}
CKPTS=${CKPTS:-"fb_best fb_latest fbcpr_best fbcpr_latest"}
ROOT=/home/charles/Robotic-Arm-FB-CPR
OUT=renders/latent_by_task
KEEP=renders/latent_round2_videos
mkdir -p $ROOT/$OUT $ROOT/logs/latent_search

echo "=== move the round-2 clips aside $(date -u +%T)"
moved=0
for t in $TASKS; do
  for f in "$OUT/$t"/v2_*.mp4; do
    [ -f "$f" ] || continue
    mkdir -p "$ROOT/$KEEP/$t"
    mv "$f" "$ROOT/$KEEP/$t/" && moved=$((moved+1))
  done
done
echo "  moved $moved clips to $KEEP"

echo "=== render the round-3 clips $(date -u +%T)"
# the envs load "../simulation/scene.xml" relative to the CWD, so the renderer must run from src/; --out and the
# log paths are resolved against the script directory (temp/), hence the ../ prefixes below
cd src || exit 1
n=0; fail=0
for t in $TASKS; do
  for c in $CKPTS; do
    for kind in align eval; do
      log=../logs/latent_search/v3_vid_${t}_${c}_${kind}.log
      timeout -k 60 -s INT 900 $PY ../temp/render_latent_search.py --ckpts "$c" --tasks "$t" \
        --snap ckpt_v3 --phase v3_single --seq-phase v3_seq \
        --methods search search_mean_z seq_best seq_mu reward goal \
        --videos "$kind" --prefix v2 --out ../$OUT/$t > "$log" 2>&1
      rc=$?; n=$((n+1))
      if [ $rc -ne 0 ]; then fail=$((fail+1)); echo "  rc=$rc $t $c $kind  (see logs/latent_search/v3_vid_${t}_${c}_${kind}.log)"; fi
    done
  done
done
echo "=== done $(date -u +%T): rendered $n clips, $fail failures"
cd "$ROOT" || exit 1
for t in $TASKS; do printf '%-16s %s clips %s\n' "$t" "$(ls "$OUT/$t"/*.mp4 2>/dev/null | wc -l)" "$(du -sh "$OUT/$t" 2>/dev/null | cut -f1)"; done
du -sh $OUT $KEEP; df -h / | tail -1
