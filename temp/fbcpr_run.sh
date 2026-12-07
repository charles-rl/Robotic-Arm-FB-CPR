#!/bin/bash
# FB-CPR (stage 2) run, in parallel with the FB baseline on GPU 2 (2026-12-06).
# Companion watcher: temp/health_watch_fbcpr.sh. Driver: temp/fb_cpr_train.py.
#
# Expert sources: the six saved TQC policies in models/ (tqc_so101_lift_{center,left,right,farleft,
# farright}.zip + tqc_so101_reach.zip, each with its vec_normalize_<stem>.pkl). They are rolled out in
# MuJoCo, success-filtered, and used two ways: as `expert_slicer` trajectories for the discriminator,
# and (with --expert-in-train-buffer) appended to the FB train buffer. See temp/fb_prep_plan.md §E-G.
set -uo pipefail

REPO="/home/charles/Robotic-Arm-FB-CPR"
NAS="/mnt/idlab-nas/users/charles/robo-arm-fbcpr"
PY="$REPO/.venv/bin/python"
DATA="$NAS/data/fb"
CKPT="$NAS/checkpoints/fbcpr_run1"
EXPERT="$NAS/data/expert"
# After the disk-full crash at 486 520 updates we RESUME from the 400k checkpoint, so CPR_STEPS is the
# REMAINING update count toward the 2M target.
CPR_STEPS="${CPR_STEPS:-1600000}"
# Resume. FBcprAgent inherits FBAgent.load, so this restores config + all network weights (incl. critic and
# discriminator) + the f/b/actor optimizers; it does NOT restore the critic/discriminator optimizer state and
# the agent's z_buffer starts empty. Set RESUME_FROM="" to train from scratch.
RESUME_FROM="${RESUME_FROM-$CKPT/checkpoint}"
RESUME_STEP="${RESUME_STEP:-400000}"
INITIAL_BEST_AVG="${INITIAL_BEST_AVG:-65.55}"
# Wall-clock cap. Expert roll-out (6 sources x 60 episodes x <=200 steps, single-threaded MuJoCo) costs
# roughly 10-15 min inside this window; checkpoints land every 100k updates so an interrupt is lossless.
CPR_MAX_HOURS="${CPR_MAX_HOURS:-10}"

cd "$REPO" || exit 3
echo "$$" > logs/fbcpr.pid
if [ ! -f "$NAS/.nas_marker" ]; then
  echo "❌ $NAS/.nas_marker missing — NAS not mounted. Aborting."
  exit 3
fi
if [ -n "$RESUME_FROM" ] && [ ! -f "$RESUME_FROM/model/model.safetensors" ]; then
  echo "❌ resume checkpoint incomplete: $RESUME_FROM/model/model.safetensors — refusing to silently restart from scratch."
  exit 3
fi
# GPU 2 only, per the operator's standing instruction. Sharing it with the FB baseline run is deliberate:
# measured 115 it/s alone for FB, so expect both to slow when two trainers co-reside.
export CUDA_VISIBLE_DEVICES=2
export MUJOCO_GL=egl
export WANDB_MODE=offline

resume_args=()
if [ -n "$RESUME_FROM" ]; then resume_args+=(--resume-from "$RESUME_FROM"); fi
echo "fbcpr pid=$$ GPU=2 CPR_STEPS=$CPR_STEPS cap=${CPR_MAX_HOURS}h workdir=$CKPT expert=$EXPERT resume=${RESUME_FROM:-none}@${RESUME_STEP} initial_best=$INITIAL_BEST_AVG $(date -u +%H:%M:%S)"
(cd src && timeout -k 60 -s INT "$((CPR_MAX_HOURS * 3600))" "$PY" ../temp/fb_cpr_train.py \
  --dataset-root "$DATA" \
  --work-dir "$CKPT" \
  --expert-dir "$EXPERT" \
  --expert-model-dir "$REPO/models" \
  --expert-episodes 60 \
  --expert-in-train-buffer \
  "${resume_args[@]}" \
  --resume-step "$RESUME_STEP" \
  --initial-best-avg "$INITIAL_BEST_AVG" \
  --num-train-steps "$CPR_STEPS" \
  --eval-every-steps 100000 \
  --checkpoint-every-steps 100000 \
  --log-every-updates 1000 \
  --num-eval-episodes 10 \
  --num-inference-samples 50000 \
  --seq-length 8 \
  --expert-asm-ratio 0.2 \
  --train-goal-ratio 0.6 \
  --reg-coeff 1.0 \
  --device cuda) > logs/fb_cpr.log 2>&1
rc=$?
echo "fbcpr rc=$rc $(date -u +%H:%M:%S)$([ "$rc" = 124 ] && echo ' (wall-clock cap hit)')"
rg -e '🧪|✅|⚠️|Traceback|Error|🌟' logs/fb_cpr.log | head -20
tr '\r' '\n' < logs/fb_cpr.log | grep -oE "'FPS': [0-9.]+" | tail -3

mkdir -p "$NAS/runs_archive"
rsync -rltD "$CKPT" "$NAS/runs_archive/" 2>&1 | tail -2
echo "checkpoint archive rc=$?"
df -h / | tail -1
echo "DONE rc=$rc" > logs/fbcpr.done
echo "fbcpr done $(date -u +%H:%M:%S)"
