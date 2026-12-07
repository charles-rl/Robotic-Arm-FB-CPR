#!/bin/bash
# Stage 1 FB, reference-matched config (2026-12-06). Companion to temp/health_watch_fb_v2.sh.
#
# Why a second runner instead of re-running temp/fb_queue.sh: the operator reviewed the first FB run
# (2.1M updates, γ=0.99, f 512x3) and chose to restart with the architecture/hyper-parameters of
# metamotivo/examples/fb_train_dmc.py — see temp/fb_prep_plan.md §I for the field-by-field diff and
# src/fb_train.py:45-64 for the code. The partial run's checkpoints are preserved on the NAS at
# checkpoints/fb_offline_g99_partial2.1M and its log at logs/fb_offline_g99_partial.log.
#
# GPU 2 only, per the operator's standing instruction. Detached launch + this pidfile/done-file pair is
# what the watcher keys off (bg_run alone does not survive a session reload).
set -uo pipefail

REPO="/home/charles/Robotic-Arm-FB-CPR"
NAS="/mnt/idlab-nas/users/charles/robo-arm-fbcpr"
PY="$REPO/.venv/bin/python"
DATA="$NAS/data/fb"
CKPT="$NAS/checkpoints/fb_offline_ref"
# 3M updates is the reference driver's num_train_steps (fb_train_dmc.py:143). After the disk-full crash at
# 1 275 952 updates we RESUME from the 1.2M checkpoint, so this is the REMAINING update count.
FB_STEPS="${FB_STEPS:-1800000}"
# Wall-clock cap. Measured so far: 2.1M updates in 6h13m under a shared GPU. Checkpoints every 100k
# updates, so an interrupt loses only the trailing partial block.
FB_MAX_HOURS="${FB_MAX_HOURS:-10}"
# Resume (2026-12-06). The run died at 1 275 952 updates when / hit 100%; FBAgent.load restores config,
# weights and the f/b/actor optimizers, so this continues the same run. RESUME_STEP must match the
# checkpoint (checkpoints are written at multiples of checkpoint_every_steps). Set RESUME_FROM="" to
# train from scratch. --initial-best-avg-reward keeps the NAS `best checkpoint` (avg 166.58) safe.
RESUME_FROM="${RESUME_FROM-$CKPT/checkpoint}"
RESUME_STEP="${RESUME_STEP:-1200000}"
INITIAL_BEST_AVG="${INITIAL_BEST_AVG:-166.58}"

cd "$REPO" || exit 3
echo "$$" > logs/fb_v2.pid
if [ ! -f "$NAS/.nas_marker" ]; then
  echo "❌ $NAS/.nas_marker missing — NAS not mounted. Aborting."
  exit 3
fi
if [ -n "$RESUME_FROM" ] && [ ! -f "$RESUME_FROM/model/model.safetensors" ]; then
  echo "❌ resume checkpoint incomplete: $RESUME_FROM/model/model.safetensors — refusing to silently restart from scratch."
  exit 3
fi
export CUDA_VISIBLE_DEVICES=2
export MUJOCO_GL=egl
export WANDB_MODE=offline

resume_args=()
if [ -n "$RESUME_FROM" ]; then resume_args+=(--resume-from "$RESUME_FROM"); fi
echo "fb_v2 pid=$$ GPU=2 FB_STEPS=$FB_STEPS cap=${FB_MAX_HOURS}h workdir=$CKPT resume=${RESUME_FROM:-none}@${RESUME_STEP} initial_best=$INITIAL_BEST_AVG $(date -u +%H:%M:%S)"
(cd src && timeout -k 60 -s INT "$((FB_MAX_HOURS * 3600))" "$PY" fb_train.py \
  --dataset-root "$DATA" \
  --work-dir "$CKPT" \
  --num-train-steps "$FB_STEPS" \
  "${resume_args[@]}" \
  --resume-step "$RESUME_STEP" \
  --initial-best-avg-reward "$INITIAL_BEST_AVG" \
  --eval-every-steps 100000 \
  --checkpoint-every-steps 100000 \
  --num-eval-episodes 10 \
  --num-inference-samples 50000 \
  --device cuda) > logs/fb_offline.log 2>&1
rc=$?
echo "stage A (reference config) rc=$rc $(date -u +%H:%M:%S)$([ "$rc" = 124 ] && echo ' (wall-clock cap hit)')"
tr '\r' '\n' < logs/fb_offline.log | grep -oE "'FPS': [0-9.]+" | tail -3
grep -E "🎯|🌟|⚠️|Traceback|Error" logs/fb_offline.log | head -20

mkdir -p "$NAS/runs_archive"
rsync -rltD "$REPO/src/wandb" "$NAS/runs_archive/fb_wandb" 2>&1 | tail -2
echo "wandb archive rc=$?"
df -h / | tail -1
echo "DONE rc=$rc" > logs/fb_v2.done
echo "fb_v2 done $(date -u +%H:%M:%S)"
