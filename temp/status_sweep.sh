#!/usr/bin/env bash
# status_sweep.sh — one-shot status for the five forced-cube-position lift runs.
# Throwaway probe (temp/ per AGENTS.md).
NAS=/mnt/idlab-nas/users/charles/robo-arm-fbcpr
cd /home/charles/Robotic-Arm-FB-CPR || exit 1

echo "UTC now: $(date -u '+%F %H:%M:%S')   Taipei: $(TZ=Asia/Taipei date '+%F %H:%M:%S')"
echo "sweep procs: $(pgrep -cf pos_sweep.sh)   learners: $(pgrep -cf 'run_rl.py --task lift')"
for p in center left right farleft farright; do
    # SB3 writes a plain table to a non-tty log: "Eval num_timesteps=620000, episode_reward=1443.69 +/- 4.68"
    line=$(grep -oE "Eval num_timesteps=[0-9]+, episode_reward=[0-9.]+" "logs/lift_${p}.log" 2>/dev/null | tail -1)
    t=${line#*=}; t=${t%%,*}
    e=${line##*episode_reward=}
    echo "  ${p}: eval at ${t:-?} steps   reward ${e:-?}"
done
echo
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader -i 2
echo
for p in center left right farleft farright; do
    n=$(ls "${NAS}/data/coll_${p}/lift/" 2>/dev/null | wc -l)
    m=$(ls "${NAS}/data/fb/${p}/" 2>/dev/null | tr '\n' ' ')
    echo "  coll_${p}: ${n} chunks   merged: ${m:-none}"
done
echo
echo "local disk: $(df -h . | tail -1 | awk '{print $4" free"}')"
echo "--- last watcher snapshot ---"
tail -3 logs/health_sweep.log 2>/dev/null
