#!/usr/bin/env bash
# render_latent_videos.sh — side-by-side mp4s for every (checkpoint, task) cell of the latent-search sweep.
#
# One python process per (checkpoint, task, video): MuJoCo's EGL renderer segfaults after a few create/close
# cycles inside a single process (measured on this box: renderers 0-3 succeed, the 4th core-dumps), so even two
# rendering envs in one process is flaky. A crashed cell is logged and the loop continues, and an existing mp4
# is skipped so a re-run resumes instead of redoing everything.
#
# Detached the way AGENTS.md asks for: pidfile + .done marker, so a Pi session reload can kill the watcher
# without killing the renders.
set -u
cd ~/Robotic-Arm-FB-CPR

LOGS=logs/latent_search
OUT=renders/latent_videos
CKPTS="${CKPTS:-fb_best fb_latest fbcpr_best fbcpr_latest}"
TASKS="${TASKS:-lift_center lift_left lift_right lift_far_left lift_far_right reach}"
PHASE="${PHASE:-search_es}"
ALIGN_STEPS="${ALIGN_STEPS:-120}"
EVAL_STEPS="${EVAL_STEPS:-200}"
export CUDA_VISIBLE_DEVICES=1                 # the same GPU the sweep uses; the policy is tiny
export MUJOCO_GL=egl OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 WANDB_MODE=disabled

mkdir -p "$OUT" "$LOGS"
echo "$$" > "$LOGS/render.pid"
rm -f "$LOGS/render.done"
echo "render start $(date -Is) pid $$ ckpts=[$CKPTS] tasks=[$TASKS] phase=$PHASE"

for c in $CKPTS; do
    for t in $TASKS; do
        if [ ! -f "$LOGS/$PHASE/ckpt_snapshot__$c/$t/search_best.npz" ]; then
            echo "SKIP $c/$t: no $PHASE z file"
            continue
        fi
        for v in align eval; do
            if [ -f "$OUT/${c}_${t}_${v}.mp4" ]; then
                echo "have ${c}_${t}_${v}.mp4"
                continue
            fi
            (
                cd src
                timeout -k 30 -s INT 900 ../.venv/bin/python ../temp/render_latent_search.py \
                    --ckpts "$c" --tasks "$t" --phase "$PHASE" --videos "$v" \
                    --align-steps "$ALIGN_STEPS" --eval-steps "$EVAL_STEPS" \
                    --out "../$OUT" \
                    > "../$LOGS/render_${c}_${t}_${v}.log" 2>&1
            )
            rc=$?
            echo "   $c/$t/$v rc=$rc $(date -Is)  $(grep -c 'wrote ' "$LOGS/render_${c}_${t}_${v}.log" 2>/dev/null || echo 0) videos"
        done
    done
done

echo "render done $(date -Is)"
echo "videos in $OUT:"
ls -la "$OUT" | tail -5
: > "$LOGS/render.done"
