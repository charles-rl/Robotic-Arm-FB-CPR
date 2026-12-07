#!/usr/bin/env bash
# Task-grouped video comparison (round 2). One folder per task, so opening `renders/latent_by_task/lift_left/`
# shows every method for that task and nothing else:
#
#   v2_align_<ckpt>.mp4   expert replay | single-z LATENT SEARCH | its population mean | SEQ SEARCH best |
#                         its population mean | REWARD SEARCH z | goal_inference z   (7 panels, restored expert
#                         start, burned-in running align cost)
#   v2_eval_<ckpt>.mp4    the same latents on the standard seeded eval protocol the dense numbers came from
#   v1_align_<ckpt>.mp4   the clip from the previous checkpoint snapshot, copied in so old and new weights sit
#                         side by side in the same folder
#
# One python process per clip: MuJoCo's EGL renderer core-dumps after a few create/close cycles inside one
# process (measured: renderers 0-3 fine, the 4th segfaults). Existing files are skipped, so re-running resumes.
set -uo pipefail
cd /home/charles/Robotic-Arm-FB-CPR
export CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 WANDB_MODE=disabled
PY=/home/charles/Robotic-Arm-FB-CPR/.venv/bin/python   # absolute: the script cd's into src/ before rendering
TASKS=${TASKS:-"reach lift_center lift_left lift_right lift_far_left lift_far_right"}
CKPTS=${CKPTS:-"fb_best fb_latest fbcpr_best fbcpr_latest"}
ROOT=/home/charles/Robotic-Arm-FB-CPR
OUT=renders/latent_by_task
mkdir -p $ROOT/$OUT $ROOT/logs/latent_search

echo "=== copy the v1 clips into the task folders $(date -u +%T)"
for t in $TASKS; do
  mkdir -p "$OUT/$t"
  for c in $CKPTS; do
    for kind in align eval; do
      src="renders/latent_videos/${c}_${t}_${kind}.mp4"
      if [ -f "$src" ] && [ ! -f "$OUT/$t/v1_${kind}_$c.mp4" ]; then cp -p "$src" "$OUT/$t/v1_${kind}_$c.mp4"; fi
    done
  done
done

echo "=== render the v2 clips $(date -u +%T)"
# the envs load "../simulation/scene.xml" relative to the CWD, so the renderer must run from src/; --out and the
# log paths are resolved against the script directory (temp/), hence the ../ prefixes below
cd src || exit 1
n=0; fail=0
for t in $TASKS; do
  for c in $CKPTS; do
    for kind in align eval; do
      dst="$ROOT/$OUT/$t/v2_${kind}_$c.mp4"
      [ -f "$dst" ] && continue
      log=../logs/latent_search/v2_vid_${t}_${c}_${kind}.log
      timeout -k 60 -s INT 900 $PY ../temp/render_latent_search.py --ckpts "$c" --tasks "$t" \
        --snap ckpt_v2 --phase v2_single --seq-phase v2_seq \
        --methods search search_mean_z seq_best seq_mu reward goal \
        --videos "$kind" --prefix v2 --out ../$OUT/$t > "$log" 2>&1
      rc=$?; n=$((n+1))
      if [ $rc -ne 0 ]; then fail=$((fail+1)); echo "  rc=$rc $t $c $kind  (see logs/latent_search/v2_vid_${t}_${c}_${kind}.log)"; fi
    done
  done
done
echo "=== done $(date -u +%T): rendered $n clips, $fail failures"
cd "$ROOT" || exit 1
for t in $TASKS; do printf '%-16s %s clips %s\n' "$t" "$(ls "$OUT/$t"/*.mp4 2>/dev/null | wc -l)" "$(du -sh "$OUT/$t" 2>/dev/null | cut -f1)"; done
du -sh $OUT; df -h / | tail -1
