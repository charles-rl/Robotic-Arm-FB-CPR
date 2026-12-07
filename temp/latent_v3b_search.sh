#!/usr/bin/env bash
# Round 3, resumed on GPU 2 at the operator's request: "when single-z phase is done move them to GPU 2. They
# should train in GPU 2 so that it doesn't affect my teammate's GPU". The first launch (temp/latent_v3_search.sh,
# GPU 0) was stopped at 8/24 cells — GPU 0 hosts a teammate's resident vLLM server and my processes tripled its
# contention (400 s per search generation instead of 132 s). GPU 2 is this repo's own training GPU (the live
# fb_train.py / fb_cpr_train.py runs), which the operator wants the search to share instead.
#
# Resumable: a task is skipped when its summary.json already exists, so the 8 cells the first launch finished
# (reach + lift_center for all four checkpoints) are kept and their logs are appended to, not overwritten.
# Settings are unchanged from rounds 1-2, so every round stays comparable.
set -uo pipefail
cd /home/charles/Robotic-Arm-FB-CPR
export CUDA_VISIBLE_DEVICES=2 MUJOCO_GL=egl OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 WANDB_MODE=disabled
PY=/home/charles/Robotic-Arm-FB-CPR/.venv/bin/python   # absolute: the driver cd's into src/ before launching
export TMPDIR=$PWD/logs/latent_search/tmp
NAS=/mnt/idlab-nas/users/charles/robo-arm-fbcpr
CKPTS=${CKPTS:-"fb_best fb_latest fbcpr_best fbcpr_latest"}
TASKS="reach lift_center lift_left lift_right lift_far_left lift_far_right"
mkdir -p logs/latent_search/tmp
cd src || exit 1

remaining() {   # remaining <phase> <ckpt> — tasks with no summary.json yet
  local phase=$1 c=$2 t out=()
  for t in $TASKS; do
    [ -f "../logs/latent_search/$phase/ckpt_v3__$c/$t/summary.json" ] || out+=("$t")
  done
  echo "${out[@]}"
}

run() {   # run <ckpt> <single|seq> — the two scripts take different flags, so build each call explicitly
  local c=$1 algo=$2 script extra out todo
  todo=$(remaining "v3_$algo" "$c")
  [ -z "$todo" ] && { echo "v3_$algo $c: all six tasks already done, skipping"; return 0; }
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
  echo "v3_$algo $c: running $todo"
  timeout -k 60 -s INT 7200 $PY latent_search/$script \
    --ckpt ../logs/latent_search/ckpt_v3/$c --tasks $todo \
    --expert-dir $NAS/data/expert \
    --ref-episodes 2 --eval-episodes 10 --eval-seed 1000 --seed 0 --device cuda --out $out \
    "${extra[@]}" >> ../logs/latent_search/v3_${algo}_$c.log 2>&1
  echo "v3_$algo $c rc=$?"
}

echo "=== v3b latent searches start $(date -u +%FT%TZ) on GPU 2, ckpts: $CKPTS"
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
