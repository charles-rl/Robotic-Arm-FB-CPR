#!/usr/bin/env bash
# Round 5d: finish what round 5b left undone, and keep the seeds comparable.
#
# The round-5b driver was SIGTERMed at 18:51 when the Pi session that launched it exited (the task record says
# "killed ... SIGTERM", command `bash temp/latent_r5b_search.sh 1 2 3`). It had completed run 1 except
# r5_seq_reward_run1 (0 cells, the (n,S) aggregate TypeError) and run 2's two align phases.
#
# Unlike latent_r5b_search.sh this driver SKIPS tasks whose summary.json already exists, so re-running it never
# redoes finished cells. Phases and flags are identical to 5b, so seeds stay comparable:
#   single z : ES --pairs 8 --slots 16 --gens 20 --sigma 0.25 --lr 0.5, z_0 = reward_inference
#   per-step : LSO --n 64 --iters 8 --sigma 0.0125 --lr 0.00625 --beta 1 --gamma 0.97, z_0 = tiled reward z
#   align    : 4 reference episodes, 60 scored frames
#   reward   : dense env return, 4 cost resets (11-14), 150 steps
#   hold     : 0.5/0.5 blend of the env success predicate and the wide soft ramp, same resets/horizon
#   eval     : 30 episodes from reset(seed=1000), i.e. the training-eval protocol
#
# Launch detached so a session reload cannot kill it:  setsid bash temp/latent_r5d_search.sh 2 3 &
# Usage: temp/latent_r5d_search.sh [runs...]        (default: 2 3; run 1's missing phase is included first)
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

remaining() {   # tasks of this checkpoint/phase that have no summary.json yet
  local tag=$1 c=$2 out=() t
  for t in $TASKS; do
    [ -f "../logs/latent_search/$tag/ckpt_v3__$c/$t/summary.json" ] || out+=("$t")
  done
  echo "${out[*]:-}"
}

phase() {   # phase <run> <single|seq> <align|reward|hold>
  local run=$1 form=$2 cost=$3 c todo
  local tag="r5_${form}_${cost}_run${run}"
  local obj=align
  case $cost in reward) obj=reward ;; hold) obj=hold ;; esac
  echo "--- $tag start $(date -u +%FT%TZ)"
  local pids=()
  for c in $CKPTS; do
    [ -f "../logs/latent_search/ckpt_v3/$c/model/model.safetensors" ] || { echo "SKIP $c: v3 snapshot missing"; continue; }
    todo=$(remaining "$tag" "$c")
    [ -n "$todo" ] || { echo "$tag $c: all tasks done, skipping"; continue; }
    (
      if [ "$form" = single ]; then
        local extra=(--algo es --pairs 8 --slots 16 --gens 20 --sigma 0.25 --lr 0.5 --objective $obj)
        [ "$cost" = align ] && extra+=(--ref-steps 60) || extra+=(--rollout-steps 150 --cost-seeds $COST_SEEDS)
        timeout -k 60 -s INT 5400 $PY latent_search/so101_latent_search.py \
          --ckpt ../logs/latent_search/ckpt_v3/$c --tasks $todo --expert-dir $NAS/data/expert \
          --dataset-root $NAS/data/fb --num-inference-samples 50000 \
          --ref-episodes $REFS --start-from auto --start reward \
          --eval-episodes $EVAL_EPS --eval-seed 1000 --seed $((run - 1)) --device cuda \
          --out ../logs/latent_search/$tag "${extra[@]}" >> "../logs/latent_search/${tag}_$c.log" 2>&1
      else
        local extra=(--algo lso --n 64 --sigma 0.0125 --lr 0.00625 --beta 1 --gamma 0.97 --start rewardz
                     --objective $obj --iters $ITERS)
        [ "$cost" = align ] && extra+=(--seq-steps 60 --align-steps 60) \
                            || extra+=(--seq-steps 150 --align-steps 60 --cost-seeds $COST_SEEDS)
        timeout -k 60 -s INT 7200 $PY latent_search/so101_seq_search.py \
          --ckpt ../logs/latent_search/ckpt_v3/$c --tasks $todo --expert-dir $NAS/data/expert \
          --ref-episodes $REFS --start-from auto \
          --eval-episodes $EVAL_EPS --eval-seed 1000 --seed $((run - 1)) --device cuda \
          --single-phase "r5_single_align_run${run}" \
          --out ../logs/latent_search/$tag "${extra[@]}" >> "../logs/latent_search/${tag}_$c.log" 2>&1
      fi
      echo "$tag $c rc=$?"
    ) & pids+=($!)
  done
  [ "${#pids[@]}" -gt 0 ] && wait "${pids[@]}"
  echo "--- $tag cells: $(find "../logs/latent_search/$tag" -name summary.json 2>/dev/null | wc -l)/16  end $(date -u +%FT%TZ)"
}

R5_PID=../logs/latent_search/r5d_sweep.pid
R5_DONE=../logs/latent_search/r5d_sweep.done
rm -f "$R5_DONE"
echo $$ > "$R5_PID"
for run in ${*:-"2 3"}; do
  echo "=== round 5d run $run start $(date -u +%FT%TZ)  tasks=$TASKS eval_eps=$EVAL_EPS iters=$ITERS"
  phase 1 seq    reward     # the phase round 5b lost to the aggregate bug
  phase "$run" single align
  phase "$run" seq    align
  phase "$run" single reward
  phase "$run" seq    reward
  phase "$run" single hold
  phase "$run" seq    hold
  echo "=== round 5d run $run done $(date -u +%FT%TZ)"
done
df -h / | tail -1
rm -f "$R5_PID"
echo "$(date -u +%FT%TZ) runs=$* cells=$(find ../logs/latent_search -maxdepth 1 -type d -name 'r5_*' -exec find {} -name summary.json \; | wc -l)/192" > "$R5_DONE"
