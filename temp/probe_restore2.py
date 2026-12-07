#!/usr/bin/env python3
"""probe_restore2.py -- is the lift expert-episode replay error in the STATE or in the DYNAMICS?

probe_restore.py showed lift replays diverge (frame-0 max|obs diff| 3.6e-2 at dim 22 = data.cvel[gripper],
then ~1e-2..1e-1, with termination around t=16) while reach replays match to 1e-7. This separates the two
candidate causes: (a) the restored (qpos,qvel) is not what the stored observation was computed from, versus
(b) the state is restored exactly and the MuJoCo trajectory itself is chaotic under contact.

Run:  cd src && CUDA_VISIBLE_DEVICES= MUJOCO_GL=egl ../.venv/bin/python ../temp/probe_restore2.py lift_center
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import latent_search.so101_latent_search as ls  # pyright: ignore[reportMissingImports]  # noqa: E402

task = sys.argv[1] if len(sys.argv) > 1 else "lift_center"
NAS = "/mnt/idlab-nas/users/charles/robo-arm-fbcpr"
env = ls.make_eval_env(task)
nq, nv = env.model.nq, env.model.nv

with np.load(f"{NAS}/data/expert/expert_{ls.EXPERT_STEM.get(task, task)}.npz") as f:
    phys = f["physics"].astype(np.float64)
    obs = f["observations"].astype(np.float64)
    acts = f["actions"]
    lens = f["ep_lengths"]
    focuses = f["cube_focus_idxs"]

starts, off = [], 0
for L in lens:
    starts.append(off)
    off += int(L)
env.reset(seed=0)
for k in range(3):
    s = starts[k]
    q, v = phys[s][:nq], phys[s][nq:nq + nv]
    got = ls.restore_episode_start(env, ls.ExpertEpisode(
        obs[s:s + 20], phys[s:s + 20], acts[s:s + 20], int(focuses[s]), 3, 20))
    dq = np.abs(env.data.qpos - q)
    dv = np.abs(env.data.qvel - v)
    print(f"\n=== ep {k}: restore vs stored physics: max|dqpos| {dq.max():.2e} max|dqvel| {dv.max():.2e}")
    print("    qpos block: " + " ".join(f"{i}:{abs(env.data.qpos[i]-q[i]):.1e}" for i in range(nq)))
    print(f"    obs[21:27] (cvel gripper) got  {np.array(got)[21:27]}")
    print(f"    obs[21:27] (cvel gripper) want {obs[s][21:27]}")
    print(f"    obs[0:6]  (qpos)        got  {np.array(got)[0:6]}")
    print(f"    obs[0:6]  (qpos)        want {obs[s][0:6]}")
    print(f"    max robot-block diff {np.abs(np.array(got)[0:29]-obs[s][0:29]).max():.2e} "
          f"cubeA {np.abs(np.array(got)[29:47]-obs[s][29:47]).max():.2e} "
          f"cubeB {np.abs(np.array(got)[47:65]-obs[s][47:65]).max():.2e}")
    print(f"    target cube z {env.data.xpos[env.target_cube_id][2]:.4f} base z {env.base_pos_world[2]:.4f} "
          f"(fallen threshold {env.base_pos_world[2]-0.1:.4f})")
    # open-loop replay: pure mj_step with the stored actions, no mink re-solve check
    o = got.copy()
    term = trunc = False
    t = 0
    for t in range(1, 20):
        o, r, term, trunc, _i = env.step(acts[s + t - 1])
        if term or trunc:
            break
    o = np.asarray(o)
    print(f"    after {t} steps: robot {np.abs(o[0:29]-obs[s+t][0:29]).max():.2e} "
          f"cubeA {np.abs(o[29:47]-obs[s+t][29:47]).max():.2e} cubeB {np.abs(o[47:65]-obs[s+t][47:65]).max():.2e} "
          f"| qpos err {np.abs(env.data.qpos-q).max():.2e} | terminated {term} truncated {trunc}")
env.close()
