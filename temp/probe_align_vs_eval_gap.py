#!/usr/bin/env python
"""Why does a latent with align cost 0.0063 (a near-perfect match to the expert trajectory) earn only ~415 dense
reward in the evaluation, when the expert policy that produced that trajectory earns ~1386?

Hypothesis: the align cost and the evaluation never see the same episode. The cost rolls from the *reference
episode's own initial state* (that cached success's cube slot and focus cube; the goal is re-sampled from it); the
evaluation rolls from ordinary `reset(seed=1000+e)` starts (focus 0, a different cube slot, a different goal). One
latent can be near-optimal for the first and mediocre for the second.

Per candidate z it prints
   align cost | dense return from the reference start | hold cost     (the cost's own protocol)
   dense return | success from the evaluation's seeded starts          (the report's protocol)
If the first return is near the expert's ~1386 and the second is a few hundred, the gap is the start distribution,
not the latent.

Run from src/ on CPU (this does not touch the training GPU):
  CUDA_VISIBLE_DEVICES= MUJOCO_GL=egl ../.venv/bin/python ../temp/probe_align_vs_eval_gap.py [ckpt] [task]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "latent_search"))
import so101_latent_search as single  # pyright: ignore[reportMissingImports]  # noqa: E402  (path shim first)

NAS = Path("/mnt/idlab-nas/users/charles/robo-arm-fbcpr")
DEV = "cpu"


def main() -> None:
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "ckpt_v3/fb_best"
    task = sys.argv[2] if len(sys.argv) > 2 else "lift_left"
    stem = single.EXPERT_STEM.get(task, task)
    refs = single.load_expert_episodes(str(NAS / f"data/expert/expert_{stem}.npz"), 4, 60)
    agent, _kind = single.load_agent(str(ROOT / "logs/latent_search" / ckpt), DEV)
    envs = [single.make_eval_env(task, refs[i % len(refs)].focus_idx) for i in range(8)]
    problem = single.AlignProblem(agent, refs, envs, DEV, objective="both", cost_seeds=(11, 12, 13, 14),
                                  rollout_steps=150)
    run = ROOT / "logs/latent_search/smoke_hold4" / ("__".join(ckpt.split("/"))) / task
    zf = np.load(run / "search_best.npz")
    cands = {"goal": zf["z_all"][0], "trajmean": zf["z_all"][1], "reward": zf["z_all"][2],
             "random": zf["z_all"][3], "searched": zf["z_all"][4], "pop_mean": zf["z_all"][5]}
    proto = single.make_eval_env(task)
    is_lift = task.startswith("lift")
    print(f"{'z':10s} {'align':>7s} {'ret@ref':>8s} {'hold':>6s} {'ret@eval':>9s} {'succ':>5s}")
    for name, z in cands.items():
        zp = single.project_z(np.asarray(z, dtype=np.float64))
        sc = problem.score(np.repeat(zp[None], 1, axis=0))
        mode, seed, _res = problem.starts[0]
        ret_ref = problem.rollout_return(problem.envs[0], zp, seed=seed if mode == "reset" else 0)
        ev = single.eval_z(proto, agent._model, zp, 10, 1000, is_lift)
        print(f"{name:10s} {float(sc.align_cost[0]):7.4f} {ret_ref:8.1f} {float(sc.hold_cost[0]):6.4f} "
              f"{ev['reward_mean']:9.1f} {ev['success_rate']:5.2f}")
    print("\nreference episodes: focus", [r.focus_idx for r in refs],
          "| qpos z of the active cube at frame 0:",
          [round(float(r.physics[0][31 if r.focus_idx == 0 else 49]), 4) for r in refs])
    # 31 / 49 are the cube-A / cube-B z slots used by src/environment.py:507-508
    print("cost protocol: 150 steps from the reference start (align scored over --ref-steps 60).")
    print("eval protocol: the full 200-step episode from reset(seed=1000..1009), focus 0, goal re-sampled.")


if __name__ == "__main__":
    main()
