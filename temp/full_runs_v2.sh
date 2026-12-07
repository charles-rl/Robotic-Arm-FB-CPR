#!/usr/bin/env bash
# One-off launcher for the 500k reach + 1M lift pair (temp/ per AGENTS.md).
#
# Overrides vs repo defaults (src/train.py CONFIG):
#   TOTAL_TIMESTEPS  reach 500_000 / lift 1_000_000   (user choice)
#   EVAL_FREQ        2_000 -> 10_000                  (keeps eval overhead ~3% of wall time)
#   SAVE_FREQ        effectively disabled             (user choice: final + best_model only)
#   CUDA_VISIBLE_DEVICES=2, MUJOCO_GL=egl, WANDB_MODE=offline (no W&B API key on this box)
#
# Must run with CWD == src/ because environment.py resolves "../simulation/scene.xml" from the CWD.
# Stages are sequential on one GPU; a stage failure does not stop the rest (no `set -e`).
set -uo pipefail
cd "$(dirname "$0")/../src" || exit 1

export CUDA_VISIBLE_DEVICES=2
export MUJOCO_GL=egl
export WANDB_MODE=offline

PY=../.venv/bin/python
REPO=$(cd .. && pwd)
LOGS="$REPO/logs"
mkdir -p "$LOGS"

stage() { echo "=== [$(date '+%F %T')] $* ==="; }
disk()   { df -h "$REPO" | tail -1; }

run_task() {           # $1 task, $2 timesteps, $3 label
  local task=$1 steps=$2 label=$3
  stage "TRAIN $task  $steps steps  (TQC / delta_end_effector)"
  disk
  $PY ../temp/run_rl.py --task "$task" --timesteps "$steps" \
      --eval-freq 10000 --no-per-step-checkpoints \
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

disk
stage "ALL DONE (reach rc=$rc_reach, lift rc=$rc_lift)"
exit $((rc_reach + rc_lift))
