#!/usr/bin/env bash
# Round 2 of the latent comparison, on the CURRENT checkpoints (v2).
#
# The trainers are still running: `fb_offline_ref` resumed at the 1.2 M update axis and `fbcpr_run1`
# at 0.4 M, so these weights are ~2.2 M / ~0.92 M updates versus the ~1.28 M / ~0.49 M of the v1
# snapshots. Same settings as v1 (ES pairs 8 / slots 16 / 40 generations; LSO n 32 / 24 iterations /
# sigma 0.0125) so v1 and v2 are directly comparable; only the weights change.
#
# Sequence per checkpoint: single-z search first, then the LSO sequence search, which reads the
# single-z result (--single-phase) so both are evaluated on identical eval episodes. The four
# checkpoints run in parallel, each in its own process with its own 16 env instances.
set -uo pipefail
cd /home/charles/Robotic-Arm-FB-CPR
export CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 WANDB_MODE=disabled
# absolute: the driver cd's into src/ before launching, and a relative ./.venv/bin/python then
# resolves to src/.venv/bin/python and every run dies with 'failed to run command' (rc=1)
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
    single) script=so101_latent_search.py; out=../logs/latent_search/v2_single
            extra=(--algo es --pairs 8 --slots 16 --gens 40 --sigma 0.25 --lr 0.5 --start-from auto
                   --dataset-root $NAS/data/fb --num-inference-samples 50000 --eval-every 10 --ref-steps 60) ;;
    seq)    script=so101_seq_search.py;    out=../logs/latent_search/v2_seq
            # no --dataset-root here: the sequence search never builds the offline replay buffer, its
            # reward-inference row comes from the single-z run named by --single-phase
            extra=(--algo lso --n 32 --iters 24 --sigma 0.0125 --lr 0.00625 --beta 1 --gamma 0.97
                   --seq-steps 60 --single-phase ../logs/latent_search/v2_single) ;;
    *) echo "unknown algo $algo"; return 2 ;;
  esac
  timeout -k 60 -s INT 5400 $PY latent_search/$script \
    --ckpt ../logs/latent_search/ckpt_v2/$c --tasks $TASKS \
    --expert-dir $NAS/data/expert \
    --ref-episodes 2 --eval-episodes 10 --eval-seed 1000 --seed 0 --device cuda --out $out \
    "${extra[@]}" > ../logs/latent_search/v2_${algo}_$c.log 2>&1
  echo "v2_$algo $c rc=$?"
}

echo "=== v2 latent searches start $(date -u +%FT%TZ) ckpts: $CKPTS"
pids=()
for c in $CKPTS; do
  if [ ! -f "../logs/latent_search/ckpt_v2/$c/model/model.safetensors" ]; then
    echo "SKIP $c: v2 snapshot missing"; continue
  fi
  ( run "$c" single; run "$c" seq ) & pids+=($!)
done
wait "${pids[@]}"
echo "=== v2 latent searches done $(date -u +%FT%TZ)"
for t in v2_single v2_seq; do echo "$t: $(find ../logs/latent_search/$t -name summary.json 2>/dev/null | wc -l)/24 cells"; done
df -h / | tail -1
