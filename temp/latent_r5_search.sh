#!/usr/bin/env bash
# Round 5: decision-grade comparison of the two z forms (one z per task, one z per timestep) under BOTH cost
# functions, on 4 checkpoints x 4 tasks, 3 independent search seeds, 30 evaluation episodes.
#
# Costs (the thing being compared against each other):
#   align   1 - mean_t cos(B(s_t), B(g_t)) against --ref-episodes DIFFERENT expert episodes, each rolled from its
#           own initial state. Reference-anchored.
#   reward  1 - return/(reward_scale * rollout_steps) from --cost-seeds ordinary resets. Task-aware, no reference.
# Forms:
#   single  one latent, ES (vendor/crossembodiment/optim.py), --gens generations x 16 candidates.
#   seq     one latent per step, LSO. --seq-steps is the sequence length; it is 60 under align (the reference only
#           has ~60 comparable frames) and 150 under reward (the whole episode, so the return is fully attributed).
#           Rows `hybrid` (searched prefix, then the production latent) and `hybrid_tail_only` are evaluated too.
# Budget note (measured): one env.step here costs ~1.5-3 ms, so the unit that matters is env steps, not roll-outs:
#   seq-align  65 x 4 refs x  60 steps x 24 iters =  936k / cell;  seq-reward 65 x 4 seeds x 150 x 16 =  1.56M
#   single-align 16 x 4 x 60 x 20 = 77k / cell;                  single-reward 16 x 4 x 150 x 20 =  192k
# ~2 h per run on GPU 2 (this repo's own training GPU), four checkpoint processes in parallel.
# Usage: temp/latent_r5_search.sh [runs...]   (default: 1 2 3)
set -uo pipefail
cd /home/charles/Robotic-Arm-FB-CPR
export CUDA_VISIBLE_DEVICES=${R5_GPU:-2} MUJOCO_GL=egl OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 WANDB_MODE=disabled
PY=/home/charles/Robotic-Arm-FB-CPR/.venv/bin/python   # absolute: the driver cd's into src/ before launching
NAS=/mnt/idlab-nas/users/charles/robo-arm-fbcpr
CKPTS="fb_best fb_latest fbcpr_best fbcpr_latest"
TASKS="reach lift_center lift_left lift_far_right"
EVAL_EPS=${R5_EVAL_EPS:-30}
COST_SEEDS="11,12,13,14"
REFS=4
mkdir -p logs/latent_search/tmp
cd src || exit 1

done_cells() { find "../logs/latent_search/$1" -name summary.json 2>/dev/null | wc -l; }

phase() {   # phase <run> <single|seq> <align|reward>
  local run=$1 form=$2 cost=$3 c
  local tag="r5_${form}_${cost}_run${run}"
  echo "--- $tag start $(date -u +%FT%TZ)"
  local pids=()
  for c in $CKPTS; do
    [ -f "../logs/latent_search/ckpt_v3/$c/model/model.safetensors" ] || { echo "SKIP $c: v3 snapshot missing"; continue; }
    (
      if [ "$form" = single ]; then
        local extra=(--algo es --pairs 8 --slots 16 --gens 20 --sigma 0.25 --lr 0.5)
        [ "$cost" = reward ] && extra+=(--objective reward --cost-seeds $COST_SEEDS --rollout-steps 150) \
                            || extra+=(--objective align --dataset-root "" --num-inference-samples 50000)
        timeout -k 60 -s INT 3600 $PY latent_search/so101_latent_search.py \
          --ckpt ../logs/latent_search/ckpt_v3/$c --tasks $TASKS --expert-dir $NAS/data/expert \
          --ref-episodes $REFS --ref-steps 60 --start-from auto --start reward \
          --eval-episodes $EVAL_EPS --eval-seed 1000 --seed $((run - 1)) --device cuda \
          --out ../logs/latent_search/$tag "${extra[@]}" >> "../logs/latent_search/${tag}_$c.log" 2>&1
      else
        local extra=(--algo lso --n 64 --sigma 0.0125 --lr 0.00625 --beta 1 --gamma 0.97 --start rewardz)
        # the align run scores 60 reference frames; the reward run must attribute the whole episode
        [ "$cost" = reward ] && extra+=(--objective reward --cost-seeds $COST_SEEDS --seq-steps 150 --iters 16) \
                            || extra+=(--objective align --seq-steps 60 --align-steps 60 --iters 24)
        timeout -k 60 -s INT 5400 $PY latent_search/so101_seq_search.py \
          --ckpt ../logs/latent_search/ckpt_v3/$c --tasks $TASKS --expert-dir $NAS/data/expert \
          --ref-episodes $REFS --start-from auto --align-steps 60 \
          --eval-episodes $EVAL_EPS --eval-seed 1000 --seed $((run - 1)) --device cuda \
          --single-phase "r5_single_align_run${run}" \
          --out ../logs/latent_search/$tag "${extra[@]}" >> "../logs/latent_search/${tag}_$c.log" 2>&1
      fi
      echo "$tag $c rc=$?"
    ) & pids+=($!)
  done
  wait "${pids[@]}"
  echo "--- $tag cells: $(done_cells "$tag")/16  end $(date -u +%FT%TZ)"
}

RUNS=${*:-"1 2 3"}
R5_PID=../logs/latent_search/r5_sweep.pid
R5_DONE=../logs/latent_search/r5_sweep.done
rm -f "$R5_DONE"
echo $$ > "$R5_PID"
for run in $RUNS; do
  echo "=== round 5 run $run start $(date -u +%FT%TZ)  (tasks: $TASKS, ckpts: $CKPTS, eval episodes: $EVAL_EPS)"
  phase "$run" single align
  phase "$run" seq    align
  phase "$run" single reward
  phase "$run" seq    reward
  echo "=== round 5 run $run done $(date -u +%FT%TZ)"
done
echo "=== round 5 finished $(date -u +%FT%TZ)"
df -h / | tail -1
rm -f "$R5_PID"
echo "$(date -u +%FT%TZ) runs=$RUNS cells=$(find ../logs/latent_search -maxdepth 1 -type d -name 'r5_*' -exec find {} -name summary.json \; | wc -l)/192" > "$R5_DONE"
