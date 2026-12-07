#!/usr/bin/env bash
# Five 1M-step lift runs, one per cube spawn position, concurrently on GPU 2 (temp/ per AGENTS.md).
#
# WHY: src/fb_train.py:106-144 loads lift as <dataset_root>/{center,left,right,farleft,farright}/lift_merged.npz.
# The single FORCED_CUBE_POSITION=-1 run randomizes the spawn per reset (src/environment.py:627-629) but never
# records which position it drew (info emits self.forced_cube_pos_idx, still -1: src/environment.py:260), and the
# stored cube_pos_idxs column is all -1 -> that data cannot be split afterwards. Forced runs are the way to get
# the five per-position datasets, and they also give per-position policies for the render matrix.
#
# Cost accounting (measured): one process is one CPU core at 96% and ~13% of GPU 2, 757 MiB VRAM of 97 887 MiB,
# 88 steps/s. Five in parallel = ~65% GPU and 5-10 of 64 cores, so the five finish in roughly the time of one.
#
# Concurrency safety: --model-label suffixes RUN_NAME/MODEL_PATH/STATS_PATH (without it both runs would write
# ../models/tqc_so101_lift.zip, src/train.py:56-57) and --dataset-dir isolates the chunk streams, because
# chunk_id restarts at 0 in every process (src/train.py:153).
#
#   bash temp/pos_sweep.sh                    # waits for the running lift job, then launches all five
#   TIMESTEPS=5000 bash temp/pos_sweep.sh     # cheap dry run of the whole pipeline
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

REPO=$(pwd)
PY="$REPO/.venv/bin/python"
NAS=/mnt/idlab-nas/users/charles/robo-arm-fbcpr
LOGS="$REPO/logs"
POSITIONS=(center left right farleft farright)   # index == forced_cube_pos_idx (src/fb_train.py:106)

TIMESTEPS=${TIMESTEPS:-1000000}
EVAL_FREQ=${EVAL_FREQ:-10000}
STAGGER=${STAGGER:-45}       # seconds between launches, so the five eval/probe stages drift apart
WAIT_LIMIT=${WAIT_LIMIT:-300} # 1-min polls waiting for the previous orchestrator to finish

export CUDA_VISIBLE_DEVICES=2 MUJOCO_GL=egl WANDB_MODE=offline
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2   # torch would otherwise spawn 64 threads per process
mkdir -p "$LOGS" "$REPO/renders"
say() { echo "[$(date '+%F %T')] $*"; }

[ -f "$NAS/.nas_marker" ] || { say "ABORT: $NAS is not mounted (no .nas_marker)"; echo "rc=3 nas-unmounted" > "$LOGS/pos_sweep.done"; exit 3; }

# Write the pidfile BEFORE waiting, so temp/health_watch_sweep.sh can track this process from t=0
# (a missing pidfile would otherwise look like a dead sweep for the first hours).
echo $$ > "$LOGS/pos_sweep.pid"
rm -f "$LOGS/pos_sweep.done"

# Do not stack five more runs on top of the lift job that is still training.
if [ ! -f "$LOGS/orchestrator_v3.done" ]; then
  say "waiting for logs/orchestrator_v3.done (up to $((WAIT_LIMIT)) min) before starting the sweep"
  for ((w = 0; w < WAIT_LIMIT; w++)); do
    [ -f "$LOGS/orchestrator_v3.done" ] && break
    sleep 60
  done
  [ -f "$LOGS/orchestrator_v3.done" ] || say "proceeding anyway after the wait limit"
fi

run_pos() {                    # $1 = position name, $2 = forced_cube_pos_idx
  local pos=$1 idx=$2 log rid
  local ddir="$NAS/data/coll_$pos"
  mkdir -p "$ddir" "$NAS/data/fb/$pos"
  log="$LOGS/lift_${pos}.log"

  ( cd "$REPO/src" && "$PY" ../temp/run_rl.py --task lift --timesteps "$TIMESTEPS" --eval-freq "$EVAL_FREQ" \
        --rolling-checkpoint 100000 --model-label "$pos" --forced-cube-pos "$idx" --dataset-dir "$ddir" ) \
      > "$log" 2>&1
  say "train  $pos (pos_idx=$idx) rc=$? steps=$(grep -o 'total_timesteps | *[0-9]*' "$log" 2>/dev/null | tail -1)  fps=$(grep -o '[0-9.]* steps/s' "$log" 2>/dev/null | tail -1)"

  ( cd "$REPO" && "$PY" src/merge_chunks.py --task lift --input_dir "$ddir/lift" --output_dir "$NAS/data/fb/$pos" ) \
      > "$LOGS/merge_${pos}.log" 2>&1
  say "merge  $pos rc=$? -> $(ls -la "$NAS/data/fb/$pos" 2>/dev/null | awk '/merged/{print $5" bytes "$9}' | tr '\n' ' ')"

  # The run id only appears in SB3's own verbose line; plot_rewards.py cannot infer it from the task name
  # now that five lift runs share src/runs and all have eval episode length 200.
  rid=$(grep -m1 -o 'Logging to runs/[A-Za-z0-9]*' "$log" 2>/dev/null | cut -d/ -f2)
  if [ -n "$rid" ]; then
    ( cd "$REPO" && "$PY" temp/plot_rewards.py --task lift --run-id "$rid" \
          --out "$REPO/renders/lift_${pos}_training_rewards.png" ) > "$LOGS/plot_${pos}.log" 2>&1
    say "plot   $pos rc=$? run=$rid -> renders/lift_${pos}_training_rewards.png"
  else
    say "plot   $pos SKIPPED: no 'Logging to runs/<id>' line in $log"
  fi

  ( cd "$REPO/src" && "$PY" ../temp/success_probe.py --task lift --model-label "$pos" --forced-cube-pos "$idx" \
        --episodes 20 ) > "$LOGS/probe_${pos}.log" 2>&1
  say "probe  $pos rc=$? -> $(grep -m1 'success rate' "$LOGS/probe_${pos}.log" 2>/dev/null)"

  ( cd "$REPO/src" && "$PY" ../temp/success_probe.py --task lift --model-label "$pos" --forced-cube-pos "$idx" \
        --episodes 4 --render --label "_${pos}" ) > "$LOGS/render_${pos}.log" 2>&1
  say "render $pos rc=$? -> $(find "$REPO/renders" -name "lift_${pos}_ep*.mp4" 2>/dev/null | wc -l) clips"
}

for i in "${!POSITIONS[@]}"; do
  [ "$i" -gt 0 ] && sleep "$STAGGER"
  run_pos "${POSITIONS[$i]}" "$i" &
done
wait

say "----- sweep summary (20 deterministic episodes per position) -----"
for pos in "${POSITIONS[@]}"; do
  printf '%-9s %s\n' "$pos" "$(grep -m1 'success rate' "$LOGS/probe_${pos}.log" 2>/dev/null || echo 'no probe log')"
done
say "fb dataset tree: $(find "$NAS/data/fb" -name 'lift_merged.npz' 2>/dev/null | wc -l) lift_merged.npz, $(du -sh "$NAS/data/fb" 2>/dev/null | cut -f1) total"
say "renders: $(find "$REPO/renders" -name 'lift_*_ep*.mp4' 2>/dev/null | wc -l) lift clips, $(find "$REPO/renders" -name 'lift_*_training_rewards.png' 2>/dev/null | wc -l) pngs"

# Archive the local (fast-disk) run artifacts, then leave them in place for this session.
# Two separate NFS traps here: `rsync -a` implies -og and this export squashes every client to uid 1024,
# so chown/chgrp fail with EPERM (exit 23); and rsync does NOT create intermediate directories, so a
# missing parent gives "mkdir … failed: No such file or directory" (exit 11). Hence mkdir -p + -rltD.
mkdir -p "$NAS/runs_archive/pos_sweep"
for d in runs models wandb renders; do
  src="$REPO/src/$d/"; [ "$d" = renders ] && src="$REPO/renders/"
  [ -d "$src" ] && { rsync -rltD "$src" "$NAS/runs_archive/pos_sweep/$d/"; say "archived src/$d rc=$? -> $NAS/runs_archive/pos_sweep/$d"; }
done
df -h "$REPO" | tail -1 | awk '{print "local disk after sweep: used="$5" avail="$4}'
df -h "$NAS" 2>/dev/null | tail -1 | awk '{print "nas disk after sweep:   used="$5" avail="$4}'
echo "rc=0 finished" > "$LOGS/pos_sweep.done"
say "pos_sweep done"
