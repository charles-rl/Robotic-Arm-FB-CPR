#!/usr/bin/env bash
# Round 5b: same design as temp/latent_r5_search.sh, two corrections made after run 1 of round 5 finished.
#
#  1. The SINGLE-Z phases now ALWAYS load the replay buffer (`--dataset-root`), because without it the run writes
#     no `reward` row: the production latent `reward_inference` is then missing from that cell and the cell cannot
#     be compared with the others. Round 5 run 1's align phase (16 cells) was written without it and is deleted.
#  2. LSO gets the SAME iteration count in every phase and every run (`--iters 8`), so the align-cost and
#     reward-cost sequence searches are compared at equal budget. At n=64 that is still 2.1x the single-z
#     roll-out budget (65 x 8 = 520 roll-outs vs 16 x 20 = 320), which is the extra budget the user approved.
#
# Resumable: a task is skipped when its summary.json already exists in the phase directory.
# Usage: temp/latent_r5b_search.sh [runs...]     (default: 1 2 3)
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
ITERS=${R5_ITERS:-8}
mkdir -p logs/latent_search
cd src || exit 1

done_cells() { find "../logs/latent_search/$1" -name summary.json 2>/dev/null | wc -l; }

phase() {   # phase <run> <single|seq> <align|reward|hold>
  local run=$1 form=$2 cost=$3 c
  local tag="r5_${form}_${cost}_run${run}"
  local obj=align
  case $cost in reward) obj=reward ;; hold) obj=hold ;; esac
  echo "--- $tag start $(date -u +%FT%TZ)"
  local pids=()
  for c in $CKPTS; do
    [ -f "../logs/latent_search/ckpt_v3/$c/model/model.safetensors" ] || { echo "SKIP $c: v3 snapshot missing"; continue; }
    (
      if [ "$form" = single ]; then
        local extra=(--algo es --pairs 8 --slots 16 --gens 20 --sigma 0.25 --lr 0.5 --objective $obj)
        [ "$cost" = align ] && extra+=(--ref-steps 60) || extra+=(--rollout-steps 150 --cost-seeds $COST_SEEDS)
        timeout -k 60 -s INT 3600 $PY latent_search/so101_latent_search.py \
          --ckpt ../logs/latent_search/ckpt_v3/$c --tasks $TASKS --expert-dir $NAS/data/expert \
          --dataset-root $NAS/data/fb --num-inference-samples 50000 \
          --ref-episodes $REFS --start-from auto --start reward \
          --eval-episodes $EVAL_EPS --eval-seed 1000 --seed $((run - 1)) --device cuda \
          --out ../logs/latent_search/$tag "${extra[@]}" >> "../logs/latent_search/${tag}_$c.log" 2>&1
      else
        local extra=(--algo lso --n 64 --sigma 0.0125 --lr 0.00625 --beta 1 --gamma 0.97 --start rewardz
                     --objective $obj --iters $ITERS)
        # the align run scores 60 reference frames; reward/hold must attribute the whole episode
        [ "$cost" = align ] && extra+=(--seq-steps 60 --align-steps 60) \
                            || extra+=(--seq-steps 150 --align-steps 60 --cost-seeds $COST_SEEDS)
        timeout -k 60 -s INT 5400 $PY latent_search/so101_seq_search.py \
          --ckpt ../logs/latent_search/ckpt_v3/$c --tasks $TASKS --expert-dir $NAS/data/expert \
          --ref-episodes $REFS --start-from auto \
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
  echo "=== round 5b run $run start $(date -u +%FT%TZ)  tasks=$TASKS ckpts=$CKPTS eval_eps=$EVAL_EPS iters=$ITERS"
  phase "$run" single align
  phase "$run" seq    align
  phase "$run" single reward
  phase "$run" seq    reward
  phase "$run" single hold
  phase "$run" seq    hold
  echo "=== round 5b run $run done $(date -u +%FT%TZ)"
done
df -h / | tail -1
rm -f "$R5_PID"
echo "$(date -u +%FT%TZ) runs=$RUNS iters=$ITERS cells=$(find ../logs/latent_search -maxdepth 1 -type d -name 'r5_*' -exec find {} -name summary.json \; | wc -l)/288" > "$R5_DONE"
