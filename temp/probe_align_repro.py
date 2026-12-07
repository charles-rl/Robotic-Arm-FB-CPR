"""probe_align_repro.py — why does the SAME z get different align costs in different calls?

The smoke run reported a best sample cost of 0.0581 for a z whose probe cost (the same z, the same reference
episode, a later call) came out 0.197, and start_cost 0.203 for the `goal` z whose probe cost was 0.324. Nothing
in the rollout should be random: the start state is pinned, the policy is the mean action, and the goal is not in
the 65-dim fb_obs. So one of these must be true:

  A. the start reconstruction is not identical across calls (np.random state moves -> `_sample_target()` draws a
     different `dynamic_goal_pos`, which enters termination but not the observation),
  B. the slot envs are not equivalent to each other,
  C. the physics is chaotic and a float32 difference in the observation tensor amplifies.

Run:  cd ~/Robotic-Arm-FB-CPR/src && CUDA_VISIBLE_DEVICES= MUJOCO_GL=egl ../.venv/bin/python ../temp/probe_align_repro.py reach
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

import latent_search.so101_latent_search as ls  # noqa: E402  # pyright: ignore[reportMissingImports]

NAS = "/mnt/idlab-nas/users/charles/robo-arm-fbcpr"
task = sys.argv[1] if len(sys.argv) > 1 else "reach"
ckpt = str(SRC.parent / "logs/latent_search/ckpt_snapshot/fb_best")

agent, kind = ls.load_agent(ckpt, "cpu")
model = agent._model
refs = ls.load_expert_episodes(f"{NAS}/data/expert/expert_{ls.EXPERT_STEM.get(task, task)}.npz", 2, 40)
envs = [ls.make_eval_env(task, r.focus_idx) for r in refs * 2]
prob = ls.AlignProblem(agent, refs, envs, "cpu", "auto", 0, 8)
z = ls.project_z(np.random.default_rng(0).standard_normal(model.cfg.archi.z_dim))
mode, seed, resid = prob.starts[0]
print(f"{task} ({kind}): start mode {mode}/seed {seed} resid {resid:.2e}, ref steps {refs[0].steps}")


def cost_of(got: np.ndarray, ref_i: int = 0) -> float:
    return float(1.0 - ls.cos_per_frame(ls.embed(model, got, "cpu"), prob.Bg[ref_i]).mean())


print("A. same env, same z, three times (A varies => the start state is not reproducible across calls):")
seqs_a = []
for rep in range(3):
    got = prob.rollout_obs(envs[0], refs[0], z, 0)
    seqs_a.append(got)
    print(f"   rep{rep}: frames {len(got):3d} cost {cost_of(got):.6f} "
          f"goal {np.round(envs[0].dynamic_goal_pos, 4)} timesteps {envs[0].timesteps}")
n = min(len(s) for s in seqs_a)
print(f"   |rep1-rep0| max {np.abs(seqs_a[1][:n] - seqs_a[0][:n]).max():.3e}, "
      f"|rep2-rep0| max {np.abs(seqs_a[2][:n] - seqs_a[0][:n]).max():.3e}")

print("B. each slot env, same z (B varies => the envs are not equivalent):")
seqs_b = [prob.rollout_obs(e, refs[0], z, 0) for e in envs]
for i, got in enumerate(seqs_b):
    m = min(len(got), len(seqs_b[0]))
    print(f"   env{i}: frames {len(got):3d} cost {cost_of(got):.6f} vs env0 max {np.abs(got[:m] - seqs_b[0][:m]).max():.3e}")

print("C. manual rollout with the goal pinned after the restore (isolates the goal's effect):")


def roll(env, fixed_goal) -> tuple[np.ndarray, str]:
    o = ls.restore_episode_start(env, refs[0], mode, seed)
    drawn = env.dynamic_goal_pos.copy()
    if fixed_goal is not None:
        env.dynamic_goal_pos[:] = fixed_goal
    obs = [o.copy()]
    why = "ran full"
    for _ in range(refs[0].steps):
        a = model.act(torch.as_tensor(o, dtype=torch.float32).reshape(1, -1),
                      torch.as_tensor(z, dtype=torch.float32).reshape(1, -1), mean=True).numpy()[0]
        o, r, term, trunc, info = env.step(a)
        obs.append(o)
        if term or trunc:
            why = f"stopped: {info}"
            break
    return np.asarray(obs), f"drawn {np.round(drawn, 4)} -> {why}"


g_ref = None
for rep in range(3):
    got, why = roll(envs[0], g_ref)
    if g_ref is None:
        g_ref = envs[0].dynamic_goal_pos.copy()
    print(f"   rep{rep}: frames {len(got):3d} cost {cost_of(got):.6f} {why}")

print("D. two manual rollouts in the SAME env, goal pinned both times (pure determinism / chaos check):")
outs = [roll(envs[0], g_ref)[0] for _ in range(2)]
m = min(len(outs[0]), len(outs[1]))
print(f"   max|diff| {np.abs(outs[0][:m] - outs[1][:m]).max():.3e} over {m} frames")

print("E. does the policy action depend on float32 obs round-tripping?")
o = seqs_a[0][0]
a1 = model.act(o, z, mean=True)
a2 = model.act(torch.as_tensor(o, dtype=torch.float32).numpy(), z, mean=True)
print(f"   identical input -> max|da| {np.abs(a1 - a2).max():.3e}; a={np.round(a1, 5)}")
for env in envs:
    env.close()
