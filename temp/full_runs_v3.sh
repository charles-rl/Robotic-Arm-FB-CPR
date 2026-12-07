#!/usr/bin/env bash
# One-off launcher for the 500k reach + 1M lift pair, take 3 (temp/ per AGENTS.md).
#
# v2 was SIGTERM'd by a Pi session reload at reach/441k (surviveReload:false), so v3 differs:
#   * writes logs/orchestrator_v3.pid and logs/orchestrator_v3.done so a detached launch is observable
#   * --rolling-checkpoint 100000: checkpoint every 100k steps but only the newest intermediate is kept
#     during the run, and it is deleted when training returns -> end state is still final + best only
#   * --dataset-dir $NAS/data: rollout chunks go straight to the NAS
#     (/mnt/idlab-nas/users/charles/robo-arm-fbcpr/data/<task>/<task>_chunk_N.npz)
# Other overrides vs src/train.py CONFIG: EVAL_FREQ 2000 -> 10000; CUDA_VISIBLE_DEVICES=2,
# MUJOCO_GL=egl, WANDB_MODE=offline (no W&B API key on this box).
#
# Must run with CWD == src/ because environment.py resolves "../simulation/scene.xml" from the CWD.
# Stages are sequential on one GPU; a stage failure does not stop the rest (no `set -e`).
set -uo pipefail
cd "$(dirname "$0")/../src" || exit 1

export CUDA_VISIBLE_DEVICES=2
export MUJOCO_GL=egl
export WANDB_MODE=offline

REPO=$(cd .. && pwd)
PY="$REPO/.venv/bin/python"   # absolute: the PLOT stage cds to $REPO, where ../.venv/ does not exist
LOGS="$REPO/logs"
NAS=/mnt/idlab-nas/users/charles/robo-arm-fbcpr
DATASETS="$NAS/data"
mkdir -p "$LOGS"
echo $$ > "$LOGS/orchestrator_v3.pid"

stage() { echo "=== [$(date '+%F %T')] $* ==="; }
disk()   { df -h "$REPO" | tail -1; }

# Bail out loudly if the NAS is not mounted: with _netdev,nofail in /etc/fstab the directory
# exists but is empty, so chunk writes would fail mid-run instead of up front. The marker file is
# written once by hand on the NAS, which works even if `mountpoint` is unavailable.
if [ ! -f "$NAS/.nas_marker" ]; then
  echo "!!! $NAS is not reachable (NAS not mounted?) — refusing to start. Check: df /mnt/idlab-nas"
  echo "abort: nas not mounted" > "$LOGS/orchestrator_v3.done"
  exit 3
fi

run_task() {           # $1 task, $2 timesteps, $3 label
  local task=$1 steps=$2 label=$3
  stage "TRAIN $task  $steps steps  (TQC / delta_end_effector, rolling ckpt every 100k, datasets -> $DATASETS)"
  disk
  $PY ../temp/run_rl.py --task "$task" --timesteps "$steps" \
      --eval-freq 10000 --rolling-checkpoint 100000 --dataset-dir "$DATASETS" \
      > "$LOGS/${task}_${label}.log" 2>&1
  local rc=$?
  stage "TRAIN $task exited rc=$rc"
  disk
  if [ $rc -ne 0 ]; then
    echo "!!! $task training failed; tail of $LOGS/${task}_${label}.log:"
    tail -25 "$LOGS/${task}_${label}.log"
    return $rc
  fi

  stage "PLOT $task"
  (cd "$REPO" && $PY temp/plot_rewards.py --task "$task" > "$LOGS/plot_${task}.log" 2>&1); rc=$?
  if [ $rc -ne 0 ]; then echo "!!! plot $task failed:"; tail -20 "$LOGS/plot_${task}.log"; fi
  tail -20 "$LOGS/plot_${task}.log"

  stage "PROBE $task (20 deterministic eps, no render)"
  $PY ../temp/success_probe.py --task "$task" --episodes 20 > "$LOGS/probe_${task}.log" 2>&1; rc=$?
  if [ $rc -ne 0 ]; then echo "!!! probe $task failed:"; tail -20 "$LOGS/probe_${task}.log"; fi
  tail -8 "$LOGS/probe_${task}.log"

  stage "RENDER $task (4 episodes -> ../renders)"
  $PY ../temp/success_probe.py --task "$task" --episodes 4 --render --label "$label" \
      > "$LOGS/render_${task}.log" 2>&1; rc=$?
  if [ $rc -ne 0 ]; then echo "!!! render $task failed:"; tail -20 "$LOGS/render_${task}.log"; fi
  tail -6 "$LOGS/render_${task}.log"
  return 0
}

run_task reach 500000 500k
rc_reach=$?
stage "reach stage rc=$rc_reach"

run_task lift 1000000 1M
rc_lift=$?
stage "lift stage rc=$rc_lift"

# keep the local volume light: push the small per-run artefacts to the NAS once both stages are done
stage "ARCHIVE src/runs + src/models + src/wandb -> $NAS/runs_archive"
mkdir -p "$NAS/runs_archive"
# `-a` implies -og (preserve owner/group), which this NFS export rejects: the server squashes every client to
# uid 1024, so chgrp returns EPERM and rsync exits 23 ("some files/attrs were not transferred") even though
# every byte landed. Drop owner/group; mtimes are enough for an incremental archive.
for d in src/runs src/models src/wandb renders; do
  rsync -rltD "$REPO/$d" "$NAS/runs_archive/" || echo "⚠️  rsync $d failed (attrs only? verify with du)"
done

disk
stage "ALL DONE (reach rc=$rc_reach, lift rc=$rc_lift)"
echo "done reach_rc=$rc_reach lift_rc=$rc_lift" > "$LOGS/orchestrator_v3.done"
exit $((rc_reach + rc_lift))
