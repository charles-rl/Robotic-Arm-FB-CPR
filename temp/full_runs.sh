#!/usr/bin/env bash
# One-off launcher for the repo's normal SB3 pipeline (temp/ per AGENTS.md).
# Repo defaults kept except: 500k steps (user choice), EVAL_FREQ 10000 (user choice),
# W&B offline (no API key on this box), GPU 2 pinned (user choice).
# Must run with CWD == src/ because environment.py resolves "../simulation/scene.xml" from the CWD.
set -uo pipefail
cd "$(dirname "$0")/../src" || exit 1

export CUDA_VISIBLE_DEVICES=2
export MUJOCO_GL=egl
export WANDB_MODE=offline

PY=../.venv/bin/python

echo "=== [$(date '+%F %T')] FULL RUN 1/2: TQC / delta_end_effector / reach / 500k steps ==="
$PY ../temp/run_rl.py --task reach --timesteps 500000 --eval-freq 10000
rc_reach=$?
echo "=== [$(date '+%F %T')] reach exited rc=$rc_reach ==="

echo "=== [$(date '+%F %T')] FULL RUN 2/2: TQC / delta_end_effector / lift / 500k steps ==="
$PY ../temp/run_rl.py --task lift --timesteps 500000 --eval-freq 10000
rc_lift=$?
echo "=== [$(date '+%F %T')] lift exited rc=$rc_lift ==="

exit $((rc_reach + rc_lift))
