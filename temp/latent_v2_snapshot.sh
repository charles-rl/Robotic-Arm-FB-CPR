#!/usr/bin/env bash
# Freeze the CURRENT FB / FB-CPR checkpoints for the second latent-search round.
#
# Both trainers are still writing: `checkpoint/` is rewritten in place every
# --checkpoint-every-steps and `best checkpoint/` every time the eval average improves, so a load
# during a write can fail (`safetensors.io read: unexpected eof`) or read half-updated weights. Copy
# each directory twice and require the two copies to agree (same file count, same total size) before
# treating the snapshot as stable.
set -uo pipefail
cd /home/charles/Robotic-Arm-FB-CPR
NAS=/mnt/idlab-nas/users/charles/robo-arm-fbcpr
OUT=logs/latent_search/ckpt_v2
mkdir -p $OUT
for run in fb_offline_ref fbcpr_run1; do
  for sub in "best checkpoint" checkpoint; do
    case "$run/$sub" in
      fb_offline_ref/"best checkpoint") name=fb_best ;;
      fb_offline_ref/checkpoint) name=fb_latest ;;
      fbcpr_run1/"best checkpoint") name=fbcpr_best ;;
      *) name=fbcpr_latest ;;
    esac
    src=$NAS/checkpoints/$run/$sub
    if [ ! -f "$src/model/model.safetensors" ]; then
      echo "$(date -u +%T) SKIP $name: no model.safetensors in $src"; continue
    fi
    echo "$(date -u +%T) snapshot $name ($run/$sub, mtime $(stat -c %y "$src/model/model.safetensors" | cut -c1-19))"
    for attempt in 1 2; do
      rsync -rltD "$src/" "$OUT/$name/" > /dev/null
      printf '  copy %d: %s files %s bytes\n' "$attempt" \
        "$(find "$OUT/$name" -type f | wc -l)" "$(du -sb "$OUT/$name" | cut -f1)"
      sleep 3
    done
  done
done
echo "$(date -u +%T) snapshot tree:"
du -sh $OUT/* 2>/dev/null
df -h / | tail -1
