#!/usr/bin/env bash
# Round 4: the SAME checkpoints, tasks and hyperparameters as round 3 (logs/latent_search/ckpt_v3), but the search
# is initialised from the production `reward_inference` latent instead of the goal latent.
#   single-z : --start reward   (so101_latent_search.py: z0 = zs["reward"], was the default "goal")
#   sequence : --start rewardz  (so101_seq_search.py: mu0[t] = unit sphere of the tiled reward latent)
# Rounds 1-3 always started from `goal` / `B(g_t+1)`, i.e. the search replaced the production z; this round makes it
# refine the z that eval actually uses. Everything else is untouched so the two rounds differ only in z_0.
# Runs on GPU 2 (this repo's own training GPU, per the operator's instruction).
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
  todo=$(remaining "v4_$algo" "$c")
  [ -z "$todo" ] && { echo "v4_$algo $c: all six tasks already done, skipping"; return 0; }
  case "$algo" in
    single) script=so101_latent_search.py; out=../logs/latent_search/v4_single
            extra=(--algo es --pairs 8 --slots 16 --gens 40 --sigma 0.25 --lr 0.5 --start reward --start-from auto
                   --dataset-root $NAS/data/fb --num-inference-samples 50000 --eval-every 10 --ref-steps 60) ;;
    seq)    script=so101_seq_search.py;    out=../logs/latent_search/v4_seq
            # no --dataset-root here: the sequence search never builds the offline replay buffer, its
            # reward-inference row comes from the single-z run named by --single-phase
            extra=(--algo lso --n 32 --iters 24 --sigma 0.0125 --lr 0.00625 --beta 1 --gamma 0.97
                   --start rewardz --seq-steps 60 --single-phase ../logs/latent_search/v4_single) ;;
    *) echo "unknown algo $algo"; return 2 ;;
  esac
  echo "v4_$algo $c: running $todo"
  timeout -k 60 -s INT 7200 $PY latent_search/$script \
    --ckpt ../logs/latent_search/ckpt_v3/$c --tasks $todo \
    --expert-dir $NAS/data/expert \
    --ref-episodes 2 --eval-episodes 10 --eval-seed 1000 --seed 0 --device cuda --out $out \
    "${extra[@]}" >> ../logs/latent_search/v4_${algo}_$c.log 2>&1
  echo "v4_$algo $c rc=$?"
}

echo "=== v4 latent searches (z_0 = reward_inference) start $(date -u +%FT%TZ) on GPU 2, ckpts: $CKPTS"
pids=()
for c in $CKPTS; do
  if [ ! -f "../logs/latent_search/ckpt_v3/$c/model/model.safetensors" ]; then
    echo "SKIP $c: v3 snapshot missing"; continue
  fi
  ( run "$c" single; run "$c" seq ) & pids+=($!)
done
wait "${pids[@]}"
echo "=== v4 latent searches done $(date -u +%FT%TZ)"
for t in v4_single v4_seq; do echo "$t: $(find ../logs/latent_search/$t -name summary.json 2>/dev/null | wc -l)/24 cells"; done
df -h / | tail -1
