#!/usr/bin/env bash
# Health watcher for temp/pos_sweep.sh (five concurrent lift runs). Separate file from
# temp/health_watch.sh because (a) that one is already running and editing a live bash script is unsafe,
# and (b) one log + one pid is no longer enough: five streams need per-log progress and a NAS liveness
# check, since the collector writes straight to a `hard` NFS mount (an outage blocks the writer instead
# of erroring, so a stall is the only visible symptom).
#
# Silent while healthy; EXITS with a trace in logs/health_sweep.log on an anomaly, because a bg_run
# terminal notification is what wakes the supervising session.
#
#   bash temp/health_watch_sweep.sh
#   INTERVAL=45 MAX_ITERS=3 bash temp/health_watch_sweep.sh     # cheap loop test
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

REPO=$(pwd)
LOGS="$REPO/logs"
NAS=/mnt/idlab-nas/users/charles/robo-arm-fbcpr
PIDFILE="$LOGS/pos_sweep.pid"
DONE="$LOGS/pos_sweep.done"
HEALTH="$LOGS/health_sweep.log"
POSITIONS=(center left right farleft farright)
INTERVAL=${INTERVAL:-1200}
MAX_ITERS=${MAX_ITERS:-40}        # 20 min x 40 = ~13 h
MIN_DISK_GB=${MIN_DISK_GB:-3}

mkdir -p "$LOGS"
declare -A prev
stall_count=0

last_steps() {
  grep -o 'total_timesteps | *[0-9]*' "$1" 2>/dev/null | tail -1 | grep -o '[0-9]*$' || echo ""
}

alert() {
  { echo "!!! [$(date '+%F %T')] ANOMALY: $*"; echo "health: exited anomalous: $*" >> "$HEALTH"; } 2>&1
  echo "ANOMALY: $*"
  exit 2
}

for ((i = 1; i <= MAX_ITERS; i++)); do
  {
    echo "----- [$(date '+%F %T')] sweep health #$i -----"
    opid=$(cat "$PIDFILE" 2>/dev/null || echo "")
    if [ -n "$opid" ] && kill -0 "$opid" 2>/dev/null; then
      echo "sweep: alive pid=$opid etime=$(ps -o etime= -p "$opid" 2>/dev/null | tr -d ' ')"
    else
      echo "sweep: NOT RUNNING (pid=${opid:-unknown})"
    fi
    # pgrep -c already prints 0 when nothing matches (and exits 1), so a `|| echo 0` fallback would
    # emit a second line and poison the arithmetic test below.
    echo "trainings live: $(pgrep -fc 'run_rl.py --task lift')   post-stages: $(pgrep -fc 'success_probe.py|merge_chunks.py|plot_rewards.py')"
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader -i 2 2>/dev/null | sed 's/^/gpu2: /' || echo "gpu2: nvidia-smi failed"
    df -h "$REPO" | tail -1 | awk '{print "local disk: used="$5" avail="$4}'
    df -h "$NAS" 2>/dev/null | tail -1 | awk '{print "nas disk:   used="$5" avail="$4}'
    for pos in "${POSITIONS[@]}"; do
      f="$LOGS/lift_${pos}.log"
      if [ -f "$f" ]; then
        printf '  %-8s steps=%-8s %s\n' "$pos" "$(last_steps "$f")" \
          "$(grep -o 'Eval num_timesteps=[0-9]*, episode_reward=[^ ]*' "$f" 2>/dev/null | tail -1)"
      else
        printf '  %-8s (no log yet)\n' "$pos"
      fi
    done
    probes=0; for p in "${POSITIONS[@]}"; do [ -f "$LOGS/probe_${p}.log" ] && probes=$((probes+1)); done
    echo "fb datasets: $(find "$NAS/data/fb" -name 'lift_merged.npz' 2>/dev/null | wc -l)/5   probes: $probes/5   clips: $(find "$REPO/renders" -name 'lift_*_ep*.mp4' 2>/dev/null | wc -l)"
  } >> "$HEALTH" 2>&1

  [ -f "$DONE" ] && { echo "done marker: $(cat "$DONE")" >> "$HEALTH"; echo "sweep finished; watcher exiting"; exit 0; }

  opid=$(cat "$PIDFILE" 2>/dev/null || echo "")
  if [ -n "$opid" ] && ! kill -0 "$opid" 2>/dev/null; then
    alert "sweep pid $opid gone and $DONE missing (tail: $(tail -2 "$LOGS/pos_sweep.log" 2>/dev/null | tr '\n' ' '))"
  fi

  [ -e "$NAS/.nas_marker" ] || alert "NAS marker $NAS/.nas_marker vanished mid-run (NFS drop; the chunk writers will block)"

  for pos in "${POSITIONS[@]}"; do
    f="$LOGS/lift_${pos}.log"
    [ -f "$f" ] || continue
    if grep -qE '^Traceback|^MemoryError|CUDA out of memory' "$f" 2>/dev/null; then
      alert "crash text in $f: $(grep -E '^Traceback|^MemoryError|CUDA out of memory' "$f" | tail -1)"
    fi
    if grep -q 'SKIPPING missing path' "$LOGS/merge_${pos}.log" 2>/dev/null; then
      alert "merge_${pos}.log reports SKIPPING missing path - the merged FB set is incomplete"
    fi
  done

  # Stall gate: only alarm when every live stream is frozen AND a training process is still alive
  # (a finished position stops emitting progress lines, so per-log staleness alone is meaningless).
  live=$(pgrep -fc 'run_rl.py --task lift'); live=${live:-0}
  frozen=0; tracked=0
  for pos in "${POSITIONS[@]}"; do
    f="$LOGS/lift_${pos}.log"; [ -f "$f" ] || continue
    st=$(last_steps "$f"); [ -n "$st" ] || continue
    tracked=$((tracked + 1))
    if [ "${prev[$pos]:-}" = "$st" ]; then frozen=$((frozen + 1)); fi
    prev[$pos]=$st
  done
  if [ "$live" -gt 0 ] && [ "$tracked" -gt 0 ] && [ "$frozen" -eq "$tracked" ]; then
    stall_count=$((stall_count + 1))
    echo "note: all $tracked live streams unchanged for $stall_count consecutive check(s)" >> "$HEALTH"
    [ "$stall_count" -ge 2 ] && alert "all $tracked training streams frozen (NFS or GPU hang?) - $(tail -1 "$LOGS/lift_center.log" 2>/dev/null)"
  else
    stall_count=0
  fi

  avail_gb=$(df --output=avail -BG "$REPO" 2>/dev/null | tail -1 | tr -dc '0-9')
  [ -n "$avail_gb" ] && [ "$avail_gb" -lt "$MIN_DISK_GB" ] && alert "local disk down to ${avail_gb}G (<${MIN_DISK_GB}G)"

  sleep "$INTERVAL"
done
echo "health: hit MAX_ITERS=$MAX_ITERS without a done marker" >> "$HEALTH"
echo "watcher reached its iteration cap; sweep may still be going"
exit 3
