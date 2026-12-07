#!/usr/bin/env bash
# latent_search_sweep.sh — latent search on the four copied FB / FB-CPR checkpoints, six tasks each, plus the
# reward_inference ("reward search") baseline from src/fb_train.py so the two methods are measured on the same
# buffer, the same reference episodes and the same evaluation episodes.
#
# phase es     : ES on the latent sphere (the crossembodiment LOES default: pairs 8, sigma 0.25, lr 0.5,
#                rank fitness, project_z on every ask) — the method under test.
# phase random : random search around the best z with the SAME rollout budget. The control that shows whether ES
#                actually beats spending the env budget at random.
#
# One process per checkpoint so the 5.47 M-transition replay buffer (the reward baseline's data source) is built
# once per checkpoint instead of once per task, and the four checkpoints run concurrently: each process is one
# CPU-serial MuJoCo chain plus a few GB of GPU, and GPU 1 is otherwise idle. Detached the way AGENTS.md demands:
# pidfile + .done marker, so a Pi session reload can kill the watcher without killing the runs.
set -u
cd ~/Robotic-Arm-FB-CPR

NAS=/mnt/idlab-nas/users/charles/robo-arm-fbcpr
OUT=logs/latent_search
SNAP=$OUT/ckpt_snapshot
export CUDA_VISIBLE_DEVICES=1                 # GPU 0/2/3 are busy (the live FB and FB-CPR runs sit on 2)
export MUJOCO_GL=egl OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 WANDB_MODE=disabled
CKPTS="${CKPTS:-fb_best fb_latest fbcpr_best fbcpr_latest}"
ALGOS="${ALGOS:-es random}"
GENS="${GENS:-40}"
RUN_TIMEOUT="${RUN_TIMEOUT:-5400}"            # 90 min per (algo, checkpoint); exit 124 is expected, not a failure

[ -f "$NAS/.nas_marker" ] || { echo "REFUSING: $NAS is not mounted (no .nas_marker)"; exit 1; }
mkdir -p "$OUT"
echo "$$" > "$OUT/sweep.pid"
rm -f "$OUT/sweep.done"
echo "sweep start $(date -Is) pid $$ ckpts=[$CKPTS] algos=[$ALGOS] gens=$GENS gpu=$CUDA_VISIBLE_DEVICES"

phase() {
    local algo="$1" tag="$2"
    local pids names i c
    pids=()
    names=()
    mkdir -p "$OUT/$tag"
    for c in $CKPTS; do
        if [ ! -f "$SNAP/$c/model/model.safetensors" ]; then
            echo "SKIP $c: no $SNAP/$c/model/model.safetensors"
            continue
        fi
        echo "== $(date -Is) start $tag / $c"
        (
            cd src
            timeout -k 60 -s INT "$RUN_TIMEOUT" ../.venv/bin/python latent_search/so101_latent_search.py \
                --ckpt "../logs/latent_search/ckpt_snapshot/$c" \
                --algo "$algo" --pairs 8 --slots 16 --gens "$GENS" --sigma 0.25 --lr 0.5 \
                --start-from auto --ref-episodes 2 --ref-steps 60 \
                --eval-episodes 10 --eval-seed 1000 --eval-every 10 \
                --dataset-root "$NAS/data/fb" --num-inference-samples 50000 \
                --device cuda --out "../logs/latent_search/$tag" \
                > "../$OUT/${tag}_${c}.log" 2>&1
        ) &
        pids+=("$!")
        names+=("$c")
    done
    for i in "${!pids[@]}"; do
        wait "${pids[$i]}"
        echo "   ${names[$i]} rc=$? $(date -Is)"
    done
    : > "$OUT/$tag.phase.done"
    echo "== $(date -Is) phase $tag done"
}

for algo in $ALGOS; do
    phase "$algo" "search_$algo"
done

echo "sweep done $(date -Is)"
: > "$OUT/sweep.done"
