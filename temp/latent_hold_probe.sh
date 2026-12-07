#!/usr/bin/env bash
# The success-aligned ("hold") cost on the four cells where the dense-reward search behaved worst.
#
# Why these four: they are the cells where a high-reward latent does NOT lift the cube, so they are where a
# success-aligned cost has the most to prove. The smoke test that preceded this (12 generations, 5 eval episodes)
# went hold 0.976 -> 0.657 with eval success 0.00 -> 0.40, i.e. the first cost in this study that moved the metric.
#
# GPU: HP_GPU (default 3, idle). Round 5 owns GPU 2 with the repo's own trainers and GPU 1 is a teammate's job at
# ~100 % util, so the probe goes to the free device. Pass HP_GPU=2 to join round 5 instead.
HP_GPU=${HP_GPU:-3}
set -u
ROOT=/home/charles/Robotic-Arm-FB-CPR
cd "$ROOT" || exit 1
PY=$ROOT/.venv/bin/python
HP_GPU=${R5_GPU:-1}
export CUDA_VISIBLE_DEVICES=$HP_GPU MUJOCO_GL=egl OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 WANDB_MODE=disabled
CKPTS="fb_best fb_latest fbcpr_best fbcpr_latest"
TASKS="lift_left lift_center lift_far_right reach"
HP_PID=$ROOT/logs/latent_search/hold_probe.pid
HP_DONE=$ROOT/logs/latent_search/hold_probe.done
rm -f "$HP_DONE"; echo $$ > "$HP_PID"
cd src || exit 1

start () {                       # start <tag> <seed> <script> <args...>
    local tag=$1 seed=$2 script=$3; shift 3
    rm -f logs/latent_search/$tag.phase.done
    echo "=== $tag start $(date -u +%FT%TZ)"
    for c in $CKPTS; do
        mkdir -p logs/latent_search
        timeout -k 60 -s INT 5400 "$PY" "latent_search/$script" \
            --ckpt "../logs/latent_search/ckpt_v3/$c" --tasks $TASKS \
            --objective hold --cost-seeds 11,12,13,14 --rollout-steps 150 --ref-episodes 4 \
            --eval-episodes 30 --eval-seed 1000 --seed "$seed" \
            --out "../logs/latent_search/$tag" "$@" \
            > "../logs/latent_search/${tag}_${c}.log" 2>&1 &
    done
    wait
    echo "    $tag cells=$(find ../logs/latent_search/$tag -name summary.json 2>/dev/null | wc -l)/16 $(date -u +%FT%TZ)"
}

PHASES="${*:-single seq}"
for ph in $PHASES; do
    case $ph in
      single) start hold_single 1 so101_latent_search.py --algo es --pairs 8 --slots 16 --gens 20 --sigma 0.25 --lr 0.5 --start reward --start-from auto ;;
      seq)    start hold_seq 1 so101_seq_search.py --algo lso --n 32 --iters 8 --sigma 0.0125 --lr 0.00625 --beta 1 --gamma 0.97 --seq-steps 100 --align-steps 60 --start rewardz --single-phase ../logs/latent_search/r5_single_align_run1 ;;
    esac
done
rm -f "$HP_PID"
echo "$(date -u +%FT%TZ) phases=$PHASES" > "$HP_DONE"
