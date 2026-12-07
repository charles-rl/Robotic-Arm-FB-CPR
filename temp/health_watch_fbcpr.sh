#!/usr/bin/env bash
# Watcher for the FB / FB-CPR queue (companion to temp/fbcpr_run.sh).
# Appends a one-line snapshot every INTERVAL s and EXITS 2 (waking the session) only on:
#   - the queue process gone without logs/fbcpr.done
#   - the NAS mount marker gone (NFS is mounted `hard`, so a stall is the only symptom)
#   - Traceback / MemoryError / CUDA OOM in the live FB logs
#   - the live log not advancing for 2 consecutive checks (>= 2*INTERVAL of silence)
#   - local disk under 3 G
# Deliberately format-agnostic: progress is measured by log mtime, because the FB trainer's
# metric dicts have no step field.
set -uo pipefail

REPO="/home/charles/Robotic-Arm-FB-CPR"
NAS="/mnt/idlab-nas/users/charles/robo-arm-fbcpr"
LOGS="$REPO/logs"
PIDF="$LOGS/fbcpr.pid"
DONE="$LOGS/fbcpr.done"
OUT="$LOGS/health_fbcpr.log"
INTERVAL="${INTERVAL:-600}"   # 10 min: the 20-min cadence only caught the 2026-12-06 disk-full death AFTER both runs were gone
MAX_ITERS="${MAX_ITERS:-60}"

cd "$REPO" || exit 3
prev_freeze=""
iter=0

snap() {
  local stage live age a b
  if [ -f "$LOGS/fb_cpr.log" ] && [ "$LOGS/fb_cpr.log" -nt "$LOGS/fb_offline.log" ] 2>/dev/null; then
    stage="fb_cpr"; a="$LOGS/fb_cpr.log"
  else
    stage="fb_offline"; a="$LOGS/fb_offline.log"
  fi
  live=$(pgrep -c -f "fb_train.py|fb_cpr_train.py" || true)
  if [ -f "$a" ]; then age=$(( $(date +%s) - $(stat -c %Y "$a") )); else age="?"; fi
  b=$(grep -oE "'fb_diag': [0-9.eE+-]+" "$LOGS/fb_offline.log" "$LOGS/fb_cpr.log" 2>/dev/null | tail -1 | grep -oE "[0-9.eE+-]+$")
  local ev best ck
  ev=$(grep -ioE "(eval[^\n]{0,40}reward[^\n]{0,24}|Avg Reward: [0-9.]+)" "$a" 2>/dev/null | tail -1)
  best=$(grep -oE "New Best Model! Avg Reward: [0-9.]+" "$LOGS/fb_offline.log" "$LOGS/fb_cpr.log" 2>/dev/null | tail -1)
  ck=$(find "$NAS/checkpoints" -maxdepth 3 -name "*.pth" -o -maxdepth 3 -name "config.json" 2>/dev/null | wc -l)
  printf "#%02d %s stage=%s learners=%s log_age=%ss fb_diag=%s | %s | %s | ckpt_files=%s | gpu2=%s%% %sMiB | local_free=%s\n" \
    "$iter" "$(date -u +%H:%M)" "$stage" "$live" "$age" "${b:-?}" "${ev:0:60}" "${best:-nobest}" "$ck" \
    "$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits --id 2 2>/dev/null || echo ?)" \
    "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader --id 2 2>/dev/null || echo ?)" \
    "$(df -h / | awk 'NR==2{print $4}')"
}

silent=0
for ((i = 0; i < MAX_ITERS; i++)); do
  iter=$((i + 1))
  alarms=()
  pid=$(cat "$PIDF" 2>/dev/null || echo "")
  if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null && [ ! -f "$DONE" ]; then
    alarms+=("fb_queue pid $pid is gone but $DONE is missing")
  fi
  if [ ! -f "$NAS/.nas_marker" ]; then
    alarms+=("$NAS/.nas_marker MISSING — NAS unmounted; any writer on it is blocked by the hard mount")
  fi
  for f in "$LOGS/fb_offline.log" "$LOGS/fb_cpr.log"; do
    [ -f "$f" ] || continue
    tb=$(grep -m1 -nE "^Traceback|^MemoryError|CUDA out of memory" "$f" 2>/dev/null)
    [ -n "$tb" ] && alarms+=("error in $(basename "$f"): ${tb:0:120}")
  done

  # stall detection on the live log's mtime
  live_log=""
  if [ -f "$LOGS/fb_cpr.log" ] && [ "$LOGS/fb_cpr.log" -nt "$LOGS/fb_offline.log" ] 2>/dev/null; then
    live_log="$LOGS/fb_cpr.log"
  elif [ -f "$LOGS/fb_offline.log" ]; then
    live_log="$LOGS/fb_offline.log"
  fi
  if [ -n "$live_log" ] && [ ! -f "$DONE" ]; then
    m=$(stat -c %Y "$live_log" 2>/dev/null || echo 0)
    if [ "$m" = "$prev_freeze" ]; then silent=$((silent + 1)); else silent=0; fi
    prev_freeze="$m"
    if [ "$silent" -ge 2 ]; then
      alarms+=("$(basename "$live_log") mtime unchanged for $((silent + 1)) checks (~$(( (silent + 1) * INTERVAL / 60 )) min of silence)")
    fi
  fi

  free_kb=$(df -k / | awk 'NR==2{print $4}')
  # Mirror the live text log to the NAS each snapshot: the 2026-12-06 disk-full crash proved the local
  # filesystem is a bad place for the only copy of the training curves.
  for mf in "$LOGS/fb_offline.log" "$LOGS/fb_cpr.log"; do
    [ -f "$mf" ] || continue
    mkdir -p "$NAS/runs_archive/live_logs" 2>/dev/null
    cp "$mf" "$NAS/runs_archive/live_logs/$(basename "$mf").part" 2>/dev/null && \
      mv -f "$NAS/runs_archive/live_logs/$(basename "$mf").part" "$NAS/runs_archive/live_logs/$(basename "$mf")" 2>/dev/null
  done
  if [ "${free_kb:-0}" -lt 3000000 ]; then
    alarms+=("local disk down to $((free_kb / 1048576)) G")
  elif [ "${free_kb:-0}" -lt 8000000 ]; then
    alarms+=("local disk low: $((free_kb / 1048576)) G (< 8 G) — clear space before the next checkpoint")
  fi

  { snap; if [ ${#alarms[@]} -gt 0 ]; then echo "!!! ALARMS: ${alarms[*]}"; fi; } >> "$OUT"

  if [ ${#alarms[@]} -gt 0 ]; then silent=0; fi
  if [ -f "$DONE" ]; then echo "queue finished (rc line: $(cat "$DONE"))" >> "$OUT"; break; fi
  if [ ${#alarms[@]} -gt 0 ] && [ $silent -ge 2 ]; then
    echo "ALARM x$silent — waking the session; see $OUT" >> "$OUT"
    exit 2
  fi
  if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null && [ -f "$DONE" ]; then break; fi
  sleep "$INTERVAL"
done
exit 0
