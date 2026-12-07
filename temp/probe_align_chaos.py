"""probe_align_chaos.py — how rugged is the align objective, and is a rollout reproducible on GPU?

The probe_align_repro run on CPU showed the rollout is bit-reproducible (identical env, identical z -> identical
observations, cost 0.241454 every time, all four slot envs identical). Yet the GPU smoke run scored the *same*
z at 0.058 inside the search loop and 0.197 in the later probe, and the `goal` z at 0.203 at start and 0.324 in
the probe. Those z vectors differ only by float32/float64 round-tripping (~1e-8), so either the align cost is
chaotic in z (a contact event flips within 40 steps) or something else changed between the two calls.

This measures exactly that, on the device the sweep will use:

  1. cost(z) repeated            -> repeatability of the evaluation itself
  2. cost(project_z(z + d*u))    for d = 1e-8 … 1e-1 -> sensitivity of the cost to z
  3. same z on cuda and on cpu   -> whether the device alone moves the cost

    cd ~/Robotic-Arm-FB-CPR/src
    CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl ../.venv/bin/python ../temp/probe_align_chaos.py reach 40
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

import latent_search.so101_latent_search as ls  # noqa: E402  # pyright: ignore[reportMissingImports]

NAS = "/mnt/idlab-nas/users/charles/robo-arm-fbcpr"
task = sys.argv[1] if len(sys.argv) > 1 else "reach"
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 40
device = "cuda" if len(sys.argv) <= 3 else sys.argv[3]

agent, kind = ls.load_agent(str(SRC.parent / "logs/latent_search/ckpt_snapshot/fb_best"), device)
model = agent._model
refs = ls.load_expert_episodes(f"{NAS}/data/expert/expert_{ls.EXPERT_STEM.get(task, task)}.npz", 2, steps)
envs = [ls.make_eval_env(task, r.focus_idx) for r in refs * 4]   # score() wants one env per candidate row
prob = ls.AlignProblem(agent, refs, envs, device, "auto", 0, 8)
print(f"{task} ({kind}) on {device}, ref steps {steps}, start {prob.start_report}")

rng = np.random.default_rng(0)
z0 = ls.project_z(rng.standard_normal(model.cfg.archi.z_dim))
u = rng.standard_normal(model.cfg.archi.z_dim)
u /= np.linalg.norm(u)

print("1. repeatability (same z, back to back):")
for rep in range(3):
    t = time.time()
    c = prob.score(np.repeat(z0[None], 4, axis=0))
    print(f"   rep{rep}: costs {np.round(c.cost, 6)} mean {c.cost.mean():.6f} ({time.time() - t:.1f} s)")

print("2. sensitivity to the perturbation size (cost of project_z(z0 + d*u), 4 slots each):")
for d in [1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]:
    c = prob.score(np.repeat(ls.project_z(z0 + d * u)[None], 4, axis=0))
    print(f"   d={d:.0e}: mean {c.cost.mean():.6f} spread {c.cost.max() - c.cost.min():.2e}")

print("3. the same z, different device:")
other = "cpu" if device == "cuda" else "cuda"
agent2, _ = ls.load_agent(str(SRC.parent / "logs/latent_search/ckpt_snapshot/fb_best"), other)
envs2 = [ls.make_eval_env(task, r.focus_idx) for r in refs * 2]
prob2 = ls.AlignProblem(agent2, refs, envs2, other, "auto", 0, 8)
c1 = prob.score(np.repeat(z0[None], 2, axis=0)).cost
c2 = prob2.score(np.repeat(z0[None], 2, axis=0)).cost
print(f"   {device}: {np.round(c1, 6)}   {other}: {np.round(c2, 6)}")

print("4. cost as a function of reference length (is the divergence late-arriving?):")
for n in [5, 10, 20, 40, 60]:
    if n > steps:
        break
    short = ls.load_expert_episodes(f"{NAS}/data/expert/expert_{ls.EXPERT_STEM.get(task, task)}.npz", 1, n)
    p = ls.AlignProblem(agent, short, [ls.make_eval_env(task, short[0].focus_idx)], device, "auto", 0, 8)
    a = p.score(z0[None]).cost[0]
    b = p.score(ls.project_z(z0 + 1e-5 * u)[None]).cost[0]
    print(f"   {n:3d} frames: cost {a:.6f}, perturbed {b:.6f}, |diff| {abs(a - b):.2e}")
for e in envs + envs2:
    e.close()
