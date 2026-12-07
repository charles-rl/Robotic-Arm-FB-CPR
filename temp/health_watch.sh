#!/usr/bin/env bash
# Health watcher for temp/full_runs_v3.sh (temp/ per AGENTS.md).
#
# One snapshot every 20 minutes appended to logs/health.log. Healthy runs stay silent: the script only
# EXITS on an anomaly (or when the run finishes normally), because a bg_run terminal notification is what
# wakes the supervising session. So: silent while fine, a wake-up on dead/ stalled/ disk-short/ crashed,
# and one final wake-up when logs/orchestrator_v3.done appears.
#
#   bash temp/health_watch.sh            # 20-min cadence, up to 30 iterations (~10 h)
#   INTERVAL=60 MAX_ITERS=3 bash temp/health_watch.sh    # for testing the loop cheaply
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

REPO=$(pwd)
LOGS="$REPO/logs"
NAS=/mnt/idlab-nas/users/charles/robo-arm-fbcpr
PIDFILE="$LOGS/orchestrator_v3.pid"
DONE="$LOGS/orchestrator_v3.done"
HEALTH="$LOGS/health.log"
INTERVAL=${INTERVAL:-1200}
MAX_ITERS=${MAX_ITERS:-30}
MIN_DISK_GB=${MIN_DISK_GB:-3}

mkdir -p "$LOGS"
prev_steps=""
stall=0

current_log() {           # whichever training stage is live now
  local f
  for f in "$LOGS/lift_1M.log" "$LOGS/reach_500k.log"; do
    [ -f "$f" ] && { echo "$f"; return; }
  done
  echo ""
}

last_steps() {            # last "total_timesteps | N" progress line
  local f=${1:-}
  [ -n "$f" ] || { echo ""; return; }
  grep -o 'total_timesteps | *[0-9]*' "$f" 2>/dev/null | tail -1 | grep -o '[0-9]*$' || echo ""
}

alert() {                 # leave a trace, then exit so the harness notifies
  { echo "!!! [$(date '+%F %T')] ANOMALY: $*"; echo "health: exited anomalous: $*" >> "$HEALTH"; } 2>&1
  echo "ANOMALY: $*"
  exit 2
}

for ((i = 1; i <= MAX_ITERS; i++)); do
  {
    echo "----- [$(date '+%F %T')] health #$i -----"
    opid=$(cat "$PIDFILE" 2>/dev/null || echo "")
    if [ -n "$opid" ] && kill -0 "$opid" 2>/dev/null; then
      echo "orchestrator: alive pid=$opid etime=$(ps -o etime= -p "$opid" 2>/dev/null | tr -d ' ')"
    else
      echo "orchestrator: NOT RUNNING (pid=${opid:-unknown})"
    fi
    tp=$(pgrep -f 'run_rl.py --task' | head -1)
    echo "training pid: ${tp:-none}"
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader -i 2 2>/dev/null \
      | sed 's/^/gpu2: /' || echo "gpu2: nvidia-smi failed"
    df -h "$REPO" | tail -1 | awk '{print "local disk: used="$5" avail="$4}'
    df -h "$NAS" 2>/dev/null | tail -1 | awk '{print "nas disk:   used="$5" avail="$4}' || echo "nas disk: unreachable"
    cl=$(current_log)
    st=$(last_steps "$cl")
    echo "stage log:  ${cl:-none}  steps=${st:-n/a}"
    if [ -n "$cl" ]; then
      echo "latest eval: $(grep -o 'Eval num_timesteps=[0-9]*, episode_reward=[^ ]*' "$cl" 2>/dev/null | tail -1)"
    fi
    echo "nas chunks: $(find "$NAS/data" -name '*_chunk_*.npz' -not -path '*partial*' 2>/dev/null | wc -l) live, $(du -sh "$NAS/data" 2>/dev/null | cut -f1) total"
    echo "renders:    $(find "$REPO/renders" -name '*.mp4' 2>/dev/null | wc -l) mp4, $(find "$REPO/renders" -name '*.png' 2>/dev/null | wc -l) png"
    tail -1 "$LOGS/full_v3.log" 2>/dev/null | sed 's/^/last stage: /'
  } >> "$HEALTH" 2>&1

  # ---- anomaly gates ----
  [ -f "$DONE" ] && { echo "done marker present -> $(cat "$DONE")" >> "$HEALTH"; echo "run finished; watcher exiting"; exit 0; }

  opid=$(cat "$PIDFILE" 2>/dev/null || echo "")
  if [ -n "$opid" ] && ! kill -0 "$opid" 2>/dev/null; then
    alert "orchestrator pid $opid is gone but $DONE does not exist (see tail of $LOGS/full_v3.log)"
  fi

  cl=$(current_log)
  st=$(last_steps "$cl")
  if [ -z "$st" ]; then
    if pgrep -f 'run_rl.py --task' >/dev/null 2>&1; then
      echo "note: training running but no progress line parsed yet" >> "$HEALTH"
    else
      echo "note: no training process between stages (plot/probe/render may be running)" >> "$HEALTH"
    fi
    stall=0
  elif [ "$st" = "$prev_steps" ]; then
    stall=$((stall + 1))
    echo "note: progress unchanged at $st steps for $stall consecutive check(s)" >> "$HEALTH"
    [ "$stall" -ge 2 ] && alert "training frozen at $st steps for $((stall * INTERVAL / 60)) min (log: $cl)"
  else
    stall=0
  fi
  prev_steps=$st

  avail_gb=$(df --output=avail -BG "$REPO" 2>/dev/null | tail -1 | tr -dc '0-9')
  [ -n "$avail_gb" ] && [ "$avail_gb" -lt "$MIN_DISK_GB" ] && alert "local disk down to ${avail_gb}G (<${MIN_DISK_GB}G)"

  if [ -n "$cl" ] && grep -qE '^Traceback|^MemoryError|CUDA out of memory' "$cl" 2>/dev/null; then
    alert "crash text appeared in $cl: $(grep -E '^Traceback|^MemoryError|CUDA out of memory' "$cl" | tail -1)"
  fi

  sleep "$INTERVAL"
done
echo "health: hit MAX_ITERS=$MAX_ITERS without a done marker" >> "$HEALTH"
echo "watcher reached its iteration cap; run may still be going"
exit 3
