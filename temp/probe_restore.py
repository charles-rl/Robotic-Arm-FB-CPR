#!/usr/bin/env python3
"""probe_restore.py -- where does the expert-episode replay diverge?

`src/latent_search/so101_latent_search.py:restore_episode_start` writes the expert episode's frame-0
(qpos,qvel) back into MuJoCo. Replaying the stored actions reproduces reach episodes to ~1e-7 (float32
quantisation of the stored physics) but lift episodes drift to ~1.5 in observation units. This probe says
WHEN the divergence starts, which separates "the restore is wrong" (diff large at t=1) from "contact
chaos amplifies a 1e-7 state error" (diff starts at 1e-7 and grows exponentially).

Run:  cd src && CUDA_VISIBLE_DEVICES= MUJOCO_GL=egl ../.venv/bin/python ../temp/probe_restore.py lift_center
"""
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))  # pyright: ignore[reportGeneralTypeIssues]

import latent_search.so101_latent_search as ls  # pyright: ignore[reportMissingImports]  # noqa: E402

task = sys.argv[1] if len(sys.argv) > 1 else "lift_center"
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 60

env = ls.make_eval_env(task)
path = f"/mnt/idlab-nas/users/charles/robo-arm-fbcpr/data/expert/expert_{ls.EXPERT_STEM.get(task, task)}.npz"
eps = ls.load_expert_episodes(path, 2, steps)

for k, ep in enumerate(eps):
    got0 = ls.restore_episode_start(env, ep)
    d0 = np.abs(got0 - ep.obs[0])
    print(f"\n=== episode {k}: frame-0 obs after restore vs stored: max {d0.max():.3e} mean {d0.mean():.3e}")
    # which of the 65 dims is off at frame 0 (robot 0-28, cube A 29-46, cube B 47-64)?
    worst = int(np.argmax(d0))
    block = "robot" if worst < 29 else ("cubeA" if worst < 47 else "cubeB")
    print(f"    worst dim {worst} ({block}) = {d0[worst]:.3e}")

    obs = got0.copy()
    diffs = []
    for t in range(1, ep.steps):
        obs, _r, term, trunc, _i = env.step(ep.actions[t - 1])
        diffs.append(float(np.abs(np.asarray(obs) - ep.obs[t]).max()))
        if term or trunc:
            break
    d = np.array(diffs)
    print("    per-step max|diff| (t=1..): " + " ".join(f"{t+1}:{v:.1e}" for t, v in enumerate(d[::max(1, len(d)//12)])))
    # where in the observation does the largest late error sit?
    if len(d):
        idx = int(np.argmax(d))
        obs_t = np.asarray(obs, dtype=np.float64)
        print(f"    final step max|diff| {d[-1]:.3e}; cubeA rel-pos block diff "
              f"{np.abs(np.asarray(obs)[29:32] - ep.obs[min(idx + 1, len(ep.obs) - 1)][29:32]).max():.3e}")
env.close()
