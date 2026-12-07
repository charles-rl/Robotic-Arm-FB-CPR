#!/usr/bin/env bash
# Phase 2 re-score (temp/audit_fb.md): success-probe FB + FB-CPR best/final checkpoints,
# 20 episodes/task, no rendering, 2 processes on GPU 1 + 2 on GPU 2 in parallel.
# Launch detached, per AGENTS.md long-running guidance:
#   setsid bash temp/run_phase2_probes.sh &
# Driver writes logs/phase2_rescore_2026-12-07/driver.pid and driver.done (rc per probe in *.rc).
set -u

REPO=/home/charles/Robotic-Arm-FB-CPR
NAS=/mnt/idlab-nas/users/charles/robo-arm-fbcpr
OUT="$REPO/logs/phase2_rescore_2026-12-07"
mkdir -p "$OUT"
echo $$ > "$OUT/driver.pid"
echo "phase2 driver pid $$ started $(date -u +%FT%TZ)" > "$OUT/driver.log"

if [ ! -e "$NAS/.nas_marker" ]; then
  echo "NAS marker missing at $NAS/.nas_marker — refusing to start" | tee -a "$OUT/driver.log"
  echo 2 > "$OUT/driver.rc"; touch "$OUT/driver.done"; exit 2
fi
for d in "$NAS/checkpoints/fb_offline_ref" "$NAS/checkpoints/fbcpr_run1"; do
  for c in "best checkpoint" "checkpoint"; do
    if [ ! -d "$d/$c" ]; then
      echo "missing checkpoint dir: $d/$c — refusing to start" | tee -a "$OUT/driver.log"
      echo 2 > "$OUT/driver.rc"; touch "$OUT/driver.done"; exit 2
    fi
  done
done

TASKS="reach lift_center lift_left lift_right lift_far_left lift_far_right"

launch() {
  local label="$1" gpu="$2" workdir="$3" ckpt="$4" cpr="$5"
  (
    cd "$REPO/src" || exit 2
    echo "[$label] gpu=$gpu ckpt=$ckpt started $(date -u +%FT%TZ)" >> "$OUT/driver.log"
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES="$gpu" MUJOCO_GL=egl OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
      WANDB_MODE=disabled "$REPO/.venv/bin/python" -X faulthandler \
      "$REPO/temp/fb_success_probe.py" \
      --work-dir "$workdir" --checkpoint "$ckpt" $cpr \
      --dataset-root "$NAS/data/fb" --tasks $TASKS \
      --episodes 20 --device cuda --seed 0 --label "phase2_$label" \
      > "$OUT/$label.log" 2>&1
    echo $? > "$OUT/$label.rc"
    echo "[$label] done rc=$(cat "$OUT/$label.rc") $(date -u +%FT%TZ)" >> "$OUT/driver.log"
  ) &
  echo $! > "$OUT/$label.pid"
  sleep 25  # stagger buffer loads so the 4 NAS reads do not all collide at t=0
}

launch fb_best   2 "$NAS/checkpoints/fb_offline_ref" "best checkpoint" ""
launch fb_final  2 "$NAS/checkpoints/fb_offline_ref" "checkpoint" ""
launch cpr_best  1 "$NAS/checkpoints/fbcpr_run1" "best checkpoint" "--cpr"
launch cpr_final 1 "$NAS/checkpoints/fbcpr_run1" "checkpoint" "--cpr"

wait
overall=0
for label in fb_best fb_final cpr_best cpr_final; do
  rc=$(cat "$OUT/$label.rc" 2>/dev/null || echo MISSING)
  echo "$label rc=$rc" >> "$OUT/driver.log"
  [ "$rc" = "0" ] || overall=1
done
echo "$overall" > "$OUT/driver.rc"
touch "$OUT/driver.done"
echo "phase2 driver finished overall_rc=$overall $(date -u +%FT%TZ)" >> "$OUT/driver.log"
exit "$overall"
