#!/usr/bin/env python3
"""probe_restore3.py -- which simulation instant was the expert's stored frame-0 OBSERVATION taken at?

probe_restore2 showed the restore is bit-exact in (qpos,qvel) and reproduces obs[0:6] exactly, but the
gripper spatial-velocity block (fb_obs[21:26] = data.cvel[gripper_body_id]) disagrees by 3.6e-02
(got -2.0528 vs want -2.0167). cvel is a pure function of (qpos,qvel), so the stored observation cannot
have come from the stored physics row. This scans physics[t] for t=0..5 and the post-reset state, computing
cvel for each, to find which instant yields the stored obs[21:26].

Run:  cd src && CUDA_VISIBLE_DEVICES= MUJOCO_GL=egl ../.venv/bin/python ../temp/probe_restore3.py lift_center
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
want_key = None

with np.load(f"{NAS}/data/expert/expert_{ls.EXPERT_STEM.get(task, task)}.npz") as f:
    phys = f["physics"].astype(np.float64)
    obs = f["observations"].astype(np.float64)
    lens = f["ep_lengths"]
starts, off = [], 0
for L in lens:
    starts.append(off)
    off += int(L)

s = starts[0]
want = obs[s][21:27]
print(f"stored obs[{s}][21:27] (want) = {want}")
print(f"stored physics[{s}][{nq}:{nq+6}] (arm qvel) = {phys[s][nq:nq+6]}")

env.reset(seed=0)
mujoco_reset_cvel = env.data.cvel[env.gripper_body_id].copy()
mujoco_reset_obs = np.asarray(env._get_obs_info()[0])[21:27].copy()
print(f"post-reset (no restore) cvel      = {mujoco_reset_cvel}   obs-block = {mujoco_reset_obs}")

for t in range(6):
    env.set_physics_state(phys[s + t])
    cvel = env.data.cvel[env.gripper_body_id].copy()
    o = np.asarray(env._get_obs_info()[0])
    print(f"physics[{s+t}] -> cvel {cvel}  max|obs[21:27]-want| {np.abs(o[21:27]-want).max():.3e}")

# and: does the physics row that best matches the stored obs[0] robot block give the right cvel?
env.set_physics_state(phys[s])
err = [np.abs(np.asarray(env._get_obs_info()[0])[0:29] - obs[s + t][0:29]).max() for t in range(3)]
print("robot-block err of physics[0] vs obs[0..2]:", [f"{e:.2e}" for e in err])
env.close()
