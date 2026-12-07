# Audit smoke 1: reward decomposition, FB inference rewards, hold predicate.
# Run from src/ (flat imports, CWD-relative scene.xml):
#   cd src && MUJOCO_GL=egl ../.venv/bin/python ../temp/audit_2026-12-07/final/scripts/smoke_rewards.py
import math
import sys

sys.path.insert(0, "/home/charles/Robotic-Arm-FB-CPR/src")

import mujoco
import numpy as np
import torch
from environment import SO101LiftEnv, SO101ReachEnv  # pyright: ignore[reportMissingImports]
from latent_search.so101_latent_search import hold_signal  # pyright: ignore[reportMissingImports]


def lift_dense_components(dist_ee_cube, dist_from_table, dist_to_goal, max_force, ee_above=True):
    """Exact replica of src/environment.py:586-602 (dense branch), return (total, dict)."""
    reach_reward = float(np.clip(1.0 - np.tanh(10.0 * (dist_ee_cube - 0.03)), 0.0, 1.0))
    grasp_signal = 0.5 * (1.0 + np.tanh(0.15 * (max_force - 20.0)))
    near_signal = float(np.clip(1.0 - np.tanh(15.0 * (dist_ee_cube - 0.03)), 0.0, 1.0))
    if not ee_above:
        return reach_reward, {"reach": reach_reward, "grasp": 0.0, "hoist": 0.0, "precision": 0.0}
    grasp_reward = 3.0 * grasp_signal * near_signal
    hoist_reward = float(np.tanh(7.0 * dist_from_table))
    precision_reward = (1.0 - np.tanh(10.0 * dist_to_goal)) + (2.0 * (1.0 - np.tanh(50.0 * dist_to_goal)))
    parts = {"reach": reach_reward, "grasp": float(grasp_reward), "hoist": hoist_reward,
             "precision": float(precision_reward)}
    return float(sum(parts.values())), parts


print("=== A. Lift dense reward: farmable without success ===")
print("success predicate (probe/sparse): dist_from_table>0.05 AND |cube_z-goal_z|<0.05; goal is ~0.20 above start")
scenarios = {
    "ideal success (cube at goal, gripping)": dict(dist_ee_cube=0.01, dist_from_table=0.20, dist_to_goal=0.01, max_force=50),
    "farm: gripping cube ON TABLE (never lifted)": dict(dist_ee_cube=0.01, dist_from_table=0.0, dist_to_goal=0.20, max_force=50),
    "farm: gripping, cube halfway up (goal_dz=0.10, not success)": dict(dist_ee_cube=0.01, dist_from_table=0.10, dist_to_goal=0.10, max_force=50),
    "farm: gripping, cube lifted 0.06 but goal_dz=0.14": dict(dist_ee_cube=0.01, dist_from_table=0.06, dist_to_goal=0.14, max_force=50),
    "no grip, cube at goal height": dict(dist_ee_cube=0.01, dist_from_table=0.20, dist_to_goal=0.01, max_force=0),
    "near cube only, no grip, on table": dict(dist_ee_cube=0.01, dist_from_table=0.0, dist_to_goal=0.20, max_force=0),
}
for name, kw in scenarios.items():
    tot, parts = lift_dense_components(**kw)
    print(f"  {name:58s} total/step={tot:5.3f}  x200eps={200*tot:7.1f}  parts={ {k: round(v,3) for k,v in parts.items()} }")

print("\n=== B. Lift _compute_fb_reward (env call, synthetic 65-d obs) ===")
env = SO101LiftEnv(render_mode=None, reward_type="dense", control_mode="delta_end_effector",
                   fb_train=True, evaluate=True, forced_cube_pos_idx=0, forced_cube_focus_idx=0)
env.reset(seed=0)
obs = torch.zeros((6, 65), dtype=torch.float32)
# row0: focus0, A z_rel=0.22 (target), B on table
obs[0, 31] = 0.22; obs[0, 49] = 0.01
# row1: focus1, same obs -> B is active, B on table
obs[1, 31] = 0.22; obs[1, 49] = 0.01
# row2: focus0, A z_rel=0.22 but A x_rel moved +0.9m (idx29) -- xy ignored?
obs[2, 31] = 0.22; obs[2, 29] = 0.90; obs[2, 30] = 0.80
# row3: focus0, A z_rel=0.19 (a legitimate low goal: start 0.01 + lift 0.18)
obs[3, 31] = 0.19
# row4: focus0, A z_rel=0.24 (legitimate high goal: 0.01+0.23)
obs[4, 31] = 0.24
# row5: focus0, A z_rel=0.01 (on table)
obs[5, 31] = 0.01
focus = torch.tensor([[0], [1], [0], [0], [0], [0]])
pos = torch.zeros((6, 1))
out = env._compute_fb_reward(obs, None, None, focus, pos, 0).reshape(-1)
print("  rewards rows[focus0@0.22, focus1same, focus0@0.22+xy0.9, @0.19, @0.24, @0.01] =",
      [round(float(x), 4) for x in out])
print("  expected: [1.0, ~0.122, 1.0 (xy blind), 0.741, 0.819, ~0.122]")

print("\n=== C. hold_signal / probe success are Z-ONLY for lift (xy-blind) ===")
adr = int(env.model.jnt_qposadr[env.cube_a_jnt_id])
def set_cube(p):
    env.data.qpos[adr:adr+3] = p
    env.data.qpos[adr+3:adr+7] = [1, 0, 0, 0]
    mujoco.mj_forward(env.model, env.data)
goal = env.dynamic_goal_pos.copy()
set_cube(goal)
print(f"  cube exactly at goal xyz: soft={hold_signal(env):.3f} strict={hold_signal(env, strict=True)}",
      f"dist_to_goal={np.linalg.norm(env.data.xpos[env.cube_a_id]-goal):.3f}")
side = goal.copy(); side[0] += 0.25
set_cube(side)
print(f"  cube at goal HEIGHT but +0.25m in x: soft={hold_signal(env):.3f} strict={hold_signal(env, strict=True)}",
      f"dist_to_goal={np.linalg.norm(env.data.xpos[env.cube_a_id]-goal):.3f}  <-- counts as strict success under z-only predicate")
env.close()

print("\n=== D. Reach _compute_fb_reward depends on env's CURRENT goal (pre-reset = zeros) ===")
renv = SO101ReachEnv(render_mode=None, reward_type="dense", control_mode="delta_end_effector",
                     fb_train=True, evaluate=True)
print(f"  before any reset: dynamic_goal_pos={renv.dynamic_goal_pos}, base={renv.base_pos_world}")
ee_rel = torch.tensor([[0.30, 0.0, 0.15]], dtype=torch.float32)  # dummy obs row, EE idx 12:15
full = torch.zeros((1, 65), dtype=torch.float32); full[0, 12:15] = ee_rel[0]
r_pre = float(renv._compute_fb_reward(obs=full).reshape(-1)[0])
print(f"  reward(EE rel=(0.3,0,0.15)) pre-reset goal(0,0,0 world) = {r_pre:.4f}")
for seed in (1000, 1001, 1002):
    renv.reset(seed=seed)
    goal_rel = renv.dynamic_goal_pos - renv.base_pos_world
    full[0, 12:15] = torch.tensor(goal_rel, dtype=torch.float32)
    r_at = float(renv._compute_fb_reward(obs=full).reshape(-1)[0])
    full[0, 12:15] = ee_rel[0]
    r_fix = float(renv._compute_fb_reward(obs=full).reshape(-1)[0])
    print(f"  seed={seed} goal_rel={np.round(goal_rel,3)} reward_at_goal={r_at:.3f} reward_same_fixed_EE={r_fix:.4f}")
renv.close()
print("\nPASS smoke_rewards")
