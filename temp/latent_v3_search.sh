#!/usr/bin/env bash
# Round 3 of the latent comparison, on the checkpoints as of 2026-12-06 13:23 UTC (v3).
#
# Same settings as rounds 1 and 2 (ES pairs 8 / slots 16 / 40 generations; LSO n 32 / 24 iterations /
# sigma 0.0125; 2 reference episodes, 60 scored steps; 10 eval episodes seeded 1000) so the three rounds
# are directly comparable — only the weights change. Snapshot: temp/latent_v3_snapshot.sh wrote
# logs/latent_search/ckpt_v3 and hashed it against round 2: fb_best is byte-identical to v2 (its best
# checkpoint has not moved since 10:35 UTC), the other three are new. fb_best is re-run anyway so the
# round-3 table is self-contained and the byte-identical pair doubles as a reproducibility check.
#
# GPU: 0, not 1 — GPU 1 is now a teammate's three-process job at 99 % util.
set -uo pipefail
cd /home/charles/Robotic-Arm-FB-CPR
export CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 WANDB_MODE=disabled
# absolute interpreter: the driver cd's into src/, and a relative ./.venv/bin/python then resolves to
# src/.venv/bin/python and every run dies with 'failed to run command' (rc=1)
PY=/home/charles/Robotic-Arm-FB-CPR/.venv/bin/python
export TMPDIR=$PWD/logs/latent_search/tmp
NAS=/mnt/idlab-nas/users/charles/robo-arm-fbcpr
CKPTS=${CKPTS:-"fb_best fb_latest fbcpr_best fbcpr_latest"}
TASKS="reach lift_center lift_left lift_right lift_far_left lift_far_right"
mkdir -p logs/latent_search/tmp
cd src || exit 1

run() {   # run <ckpt> <single|seq> — the two scripts take different flags, so build each call explicitly
  local c=$1 algo=$2 script extra out
  case "$algo" in
    single) script=so101_latent_search.py; out=../logs/latent_search/v3_single
            extra=(--algo es --pairs 8 --slots 16 --gens 40 --sigma 0.25 --lr 0.5 --start-from auto
                   --dataset-root $NAS/data/fb --num-inference-samples 50000 --eval-every 10 --ref-steps 60) ;;
    seq)    script=so101_seq_search.py;    out=../logs/latent_search/v3_seq
            # no --dataset-root here: the sequence search never builds the offline replay buffer, its
            # reward-inference row comes from the single-z run named by --single-phase
            extra=(--algo lso --n 32 --iters 24 --sigma 0.0125 --lr 0.00625 --beta 1 --gamma 0.97
                   --seq-steps 60 --single-phase ../logs/latent_search/v3_single) ;;
    *) echo "unknown algo $algo"; return 2 ;;
  esac
  timeout -k 60 -s INT 5400 $PY latent_search/$script \
    --ckpt ../logs/latent_search/ckpt_v3/$c --tasks $TASKS \
    --expert-dir $NAS/data/expert \
    --ref-episodes 2 --eval-episodes 10 --eval-seed 1000 --seed 0 --device cuda --out $out \
    "${extra[@]}" > ../logs/latent_search/v3_${algo}_$c.log 2>&1
  echo "v3_$algo $c rc=$?"
}

echo "=== v3 latent searches start $(date -u +%FT%TZ) ckpts: $CKPTS"
pids=()
for c in $CKPTS; do
  if [ ! -f "../logs/latent_search/ckpt_v3/$c/model/model.safetensors" ]; then
    echo "SKIP $c: v3 snapshot missing"; continue
  fi
  ( run "$c" single; run "$c" seq ) & pids+=($!)
done
wait "${pids[@]}"
echo "=== v3 latent searches done $(date -u +%FT%TZ)"
for t in v3_single v3_seq; do echo "$t: $(find ../logs/latent_search/$t -name summary.json 2>/dev/null | wc -l)/24 cells"; done
df -h / | tail -1
