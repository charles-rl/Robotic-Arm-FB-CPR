#!/usr/bin/env bash
# Queue the FB / FB-CPR runs on GPU 2 after the five-run lift sweep finishes.
#
#   stage A  offline FB (src/fb_train.py) on all six datasets
#   stage B  offline FB-CPR (temp/fb_cpr_train.py), experts = the saved TQC policies
#
# Each stage is independent: a failing stage is logged and the next still runs.
# Started detached (setsid) with a pidfile so a reload cannot kill it, same pattern as pos_sweep.sh.
#
#   setsid bash temp/fb_queue.sh > logs/fb_queue.log 2>&1 &
set -uo pipefail

REPO="/home/charles/Robotic-Arm-FB-CPR"
NAS="/mnt/idlab-nas/users/charles/robo-arm-fbcpr"
PY="$REPO/.venv/bin/python"
DATA="$NAS/data/fb"
CKPT="$NAS/checkpoints"
WAIT_PID="$REPO/logs/pos_sweep.pid"
WAIT_DONE="$REPO/logs/pos_sweep.done"
WAIT_LIMIT_MIN="${WAIT_LIMIT:-420}"
FB_STEPS="${FB_STEPS:-4000000}"
CPR_STEPS="${CPR_STEPS:-2000000}"
# Stage B (FB-CPR) is opt-in: the operator asked for the offline-FB curve first, then a review
# before spending more GPU on CPR. Run with RUN_CPR=1 to chain both.
RUN_CPR="${RUN_CPR:-0}"
# Wall-clock cap on stage A. Measured FB throughput on GPU 2 while five SB3 runs share the card is
# ~28 updates/s (logs/fb_rate.log: 'FPS': 26.8-29.3), so the 4M-update default would be ~40 h under
# contention and ~15 h even at 80/s. The loop checkpoints every --checkpoint-every-steps, so interrupting
# loses nothing but the trailing partial block: the newest checkpoint on NAS is a usable FB baseline.
FB_MAX_HOURS="${FB_MAX_HOURS:-10}"
rcB="skipped"   # set -u would make the final `echo "DONE rcA=$rcA rcB=$rcB"` die when stage B is skipped

cd "$REPO" || exit 3
echo "$$" > logs/fb_queue.pid
echo "fb_queue pid=$$ GPU=2 FB_STEPS=$FB_STEPS CPR_STEPS=$CPR_STEPS"

if [ ! -f "$NAS/.nas_marker" ]; then
  echo "❌ $NAS/.nas_marker missing — NAS not mounted. Aborting."
  exit 3
fi

# ---- wait for the collection sweep
t0=$(date +%s)
while true; do
  if [ -f "$WAIT_DONE" ]; then echo "✅ pos_sweep.done seen after $(( ($(date +%s) - t0) / 60 )) min"; break; fi
  if [ -f "$WAIT_PID" ] && ! kill -0 "$(cat "$WAIT_PID")" 2>/dev/null; then
    echo "⚠️ sweep pid dead without a .done marker; proceeding with whatever datasets exist"
    break
  fi
  if [ $(( ($(date +%s) - t0) / 60 )) -gt "$WAIT_LIMIT_MIN" ]; then
    echo "❌ waited ${WAIT_LIMIT_MIN} min for the sweep — aborting"
    exit 3
  fi
  sleep 120
done

# ---- datasets must be there
echo "--- datasets in $DATA ---"
ls -la "$DATA" 2>/dev/null | tail -n +2
for p in center left right farleft farright; do
  [ -f "$DATA/$p/lift_merged.npz" ] || echo "⚠️ missing $DATA/$p/lift_merged.npz"
done
[ -f "$DATA/reach_merged.npz" ] || echo "⚠️ missing $DATA/reach_merged.npz"

export CUDA_VISIBLE_DEVICES=2 MUJOCO_GL=egl WANDB_MODE=offline

# ---- stage A: offline FB on everything that loaded
echo "=== stage A: offline FB ($FB_STEPS updates, wall-clock cap ${FB_MAX_HOURS}h) $(date -u +%H:%M:%S) ==="
(cd src && timeout -k 60 -s INT "$((FB_MAX_HOURS * 3600))" "$PY" fb_train.py \
  --dataset-root "$DATA" \
  --work-dir "$CKPT/fb_offline" \
  --num-train-steps "$FB_STEPS" \
  --eval-every-steps 100000 \
  --checkpoint-every-steps 100000 \
  --num-eval-episodes 5 \
  --num-inference-samples 50000 \
  --device cuda) > logs/fb_offline.log 2>&1
rcA=$?
echo "stage A rc=$rcA $(date -u +%H:%M:%S)$([ "$rcA" = 124 ] && echo ' (wall-clock cap hit; newest checkpoint on NAS is the FB baseline)')"
grep -E "🎯 ->|⚠️" logs/fb_offline.log | head -12
tr '\r' '\n' < logs/fb_offline.log | grep -oE "'FPS': [0-9.]+" | tail -3

# ---- stage B: offline FB-CPR, experts from the TQC checkpoints
if [ "$RUN_CPR" != "1" ]; then
  echo "--- stage B (FB-CPR) SKIPPED: run with RUN_CPR=1 after reviewing logs/fb_offline.log ---"
else
  echo "=== stage B: offline FB-CPR ($CPR_STEPS steps) $(date -u +%H:%M:%S) ==="
(cd src && "$PY" ../temp/fb_cpr_train.py \
  --dataset-root "$DATA" \
  --work-dir "$CKPT/fb_cpr" \
  --expert-dir "$NAS/data/expert" \
  --num-train-steps "$CPR_STEPS" \
  --eval-every-steps 100000 \
  --checkpoint-every-steps 100000 \
  --num-eval-episodes 5 \
  --num-inference-samples 50000 \
  --seq-length 8 --expert-asm-ratio 0.2 --train-goal-ratio 0.6 \
  --expert-episodes 60 \
  --device cuda) > logs/fb_cpr.log 2>&1
rcB=$?
echo "stage B rc=$rcB $(date -u +%H:%M:%S)"
  grep -E "kept [0-9]+/|🎯|⚠️|Traceback" logs/fb_cpr.log | head -15
fi

# wandb history (offline) is written under src/wandb, so archive it before it accumulates
# rcB is unset when stage B was skipped, and `set -u` makes that a fatal error on the last line
rsync -rltD "$REPO/src/wandb" "$NAS/runs_archive/fb_wandb" 2>&1 | tail -2
df -h / | tail -1
# both work-dir names used by the FB runs so far; either may be absent
for d in fb_offline fb_offline_ref fbcpr_run; do
    [ -d "$NAS/checkpoints/$d" ] && rsync -rltD "$NAS/checkpoints/$d" "$NAS/runs_archive/" 2>&1 | tail -1
done
echo "DONE rcA=$rcA rcB=${rcB:-skipped}" > logs/fb_queue.done
