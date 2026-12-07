#!/usr/bin/env bash
# Third latent-search round: freeze the CURRENT FB / FB-CPR checkpoints and say which of the four
# actually moved since the v2 round, so unchanged cells can be reused instead of re-searched.
#
# Same stability rule as temp/latent_v2_snapshot.sh: both trainers are live, `checkpoint/` is rewritten
# in place every --checkpoint-every-steps and `best checkpoint/` whenever the eval average improves, so
# each directory is copied twice and the two copies must agree before the snapshot is trusted.
set -uo pipefail
cd /home/charles/Robotic-Arm-FB-CPR
NAS=/mnt/idlab-nas/users/charles/robo-arm-fbcpr
OUT=logs/latent_search/ckpt_v3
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
      printf '  copy %d: %s files %s bytes  sha %s\n' "$attempt" \
        "$(find "$OUT/$name" -type f | wc -l)" "$(du -sb "$OUT/$name" | cut -f1)" \
        "$(sha256sum "$OUT/$name/model/model.safetensors" | cut -c1-16)"
      sleep 3
    done
  done
done

echo
echo "$(date -u +%T) weights changed since the earlier rounds? (sha256 of model/model.safetensors)"
for name in fb_best fb_latest fbcpr_best fbcpr_latest; do
  cur=$(sha256sum "$OUT/$name/model/model.safetensors" 2>/dev/null | cut -d' ' -f1)
  v2=$(sha256sum "logs/latent_search/ckpt_v2/$name/model/model.safetensors" 2>/dev/null | cut -d' ' -f1)
  v1=$(sha256sum "logs/latent_search/ckpt_snapshot/$name/model/model.safetensors" 2>/dev/null | cut -d' ' -f1)
  same_v2=$([ -n "$v2" ] && [ "$cur" = "$v2" ] && echo SAME || echo NEW)
  same_v1=$([ -n "$v1" ] && [ "$cur" = "$v1" ] && echo SAME || echo NEW)
  printf '  %-13s %s  vs v2: %-4s  vs v1: %-4s\n' "$name" "${cur:0:16}" "$same_v2" "$same_v1"
done

echo
echo "$(date -u +%T) training progress recorded in the run logs (best eval average of the six tasks):"
for f in logs/fb_offline.log logs/fb_cpr.log; do
  printf '  %-22s best so far: %s   (log lines %s, mtime %s)\n' "$(basename $f)" \
    "$(grep -o 'Avg Reward: [0-9.]*' $f | tail -1)" "$(wc -l < $f)" "$(stat -c %y $f | cut -c12-19)"
done
du -sh $OUT/* 2>/dev/null
df -h / | tail -1
