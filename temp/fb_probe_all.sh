#!/usr/bin/env bash
# One probe process PER TASK (temp/ per AGENTS.md).
#
# Why: the EGL renderer itself segfaults (`Fatal Python error: Segmentation fault` inside
# mujoco/rendering/classic/renderer.py:205, reached from src/environment.py:301 via env.render()), shell
# exit rc=139. It is flaky and can hit even a single rendered env in a single process, so one process per
# task plus `-X faulthandler` keeps one crash from taking the whole matrix down. Separate processes cost one
# replay-buffer load each (~1-2 min) and are worth it. RENDER=--render only for clips; leave it empty for
# numbers.
#
#   bash temp/fb_probe_all.sh                                   # both checkpoints, all 6 tasks
#   TASKS="lift_center lift_left" EPISODES=30 bash temp/fb_probe_all.sh
#   CK_ROOT=/tmp CHECKPOINTS=fbcpr_snap RENDER=--render bash temp/fb_probe_all.sh
set -uo pipefail

REPO="/home/charles/Robotic-Arm-FB-CPR"
NAS="/mnt/idlab-nas/users/charles/robo-arm-fbcpr"
PY="$REPO/.venv/bin/python"
EPISODES="${EPISODES:-20}"
REACH_EPISODES="${REACH_EPISODES:-20}"
TASKS="${TASKS:-reach lift_center lift_left lift_right lift_far_left lift_far_right}"
CHECKPOINTS="${CHECKPOINTS:-fb_offline_ref fbcpr_run1}"
CK_ROOT="${CK_ROOT:-$NAS/checkpoints}"
RENDER="${RENDER:-}"          # leave empty for numbers; --render is what segfaults
OUT="${OUT:-$REPO/logs/fb_probe_all.log}"
case "$OUT" in /*) ;; *) OUT="$REPO/$OUT" ;; esac   # the probe runs with CWD=src, so keep it absolute

export CUDA_VISIBLE_DEVICES=2 MUJOCO_GL=egl SDL_VIDEODRIVER=dummy
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1

: > "$OUT"
for ckpt in $CHECKPOINTS; do
  for task in $TASKS; do
    nep=$EPISODES; [ "$task" = "reach" ] && nep=$REACH_EPISODES
    cpr=""; case "$ckpt" in *cpr*) cpr="--cpr" ;; esac
    echo "######## $ckpt :: $task ($nep eps) $(date -u +%H:%M:%S)" >> "$OUT"
    ( cd "$REPO/src" && "$PY" -X faulthandler ../temp/fb_success_probe.py \
        --work-dir "$CK_ROOT/$ckpt" --dataset-root "$NAS/data/fb" \
        --tasks "$task" --episodes "$nep" --num-inference-samples 50000 \
        --label "$ckpt" $RENDER $cpr >> "$OUT" 2>&1 )
    echo "rc=$? $ckpt $task $(date -u +%H:%M:%S)" >> "$OUT"
  done
done

echo "==== COMBINED SUMMARY ===="
grep -E '^(reach|lift_[a-z_]+): success rate|^rc=|^######## ' "$OUT"
