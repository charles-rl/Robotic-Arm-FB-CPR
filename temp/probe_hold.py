# ruff: noqa: I001  # the sys.path shim below sits inside the import block (same convention as src/train_rnd.py:21)
"""
Probe: is a success-aligned cost actually NON-DEGENERATE on these checkpoints? (temp/ per AGENTS.md)

The first `hold` definition — a 4 cm ramp on `cube z - object_start_height > 0.05` multiplied by a 4 cm ramp on
`|cube z - goal z| < 0.05` — turned out to be exactly 0 for every z tried on ckpt_v3/fbcpr_best/lift_left: the
search printed `start 1.0000 -> best 0.9987`, i.e. a flat cost with no gradient. That is the expected failure of
a threshold cost, so before picking constants I measure what the roll-outs actually reach.

For several z (reward_inference, goal, and random ones) this rolls from the cost seeds and reports, per episode:
  max cube lift above its start height, min |cube z - goal z|, min ee-to-goal distance,
and the hold value under three candidate definitions:
  strict    the threshold version (what failed)
  progress  10 cm lift ramp x 30 cm goal-height ramp
  progress2 20 cm lift ramp x 40 cm goal-height ramp
so the band can be chosen where the population actually separates.

    cd src && CUDA_VISIBLE_DEVICES=2 MUJOCO_GL=egl ../.venv/bin/python ../temp/probe_hold.py fbcpr_best lift_left
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from environment import SO101LiftEnv, SO101ReachEnv  # pyright: ignore[reportMissingImports]  # noqa: E402
from latent_search.so101_latent_search import (  # pyright: ignore[reportMissingImports]  # noqa: E402
    baseline_zs,
    load_agent,
    load_expert_episodes,
)

CKPT = ROOT / "logs/latent_search/ckpt_v3"


def ramp(x: np.ndarray | float, lo: float, hi: float) -> np.ndarray | float:
    return np.clip((np.asarray(x) - lo) / (hi - lo), 0.0, 1.0)


def main() -> int:
    ck = sys.argv[1] if len(sys.argv) > 1 else "fbcpr_best"
    task = sys.argv[2] if len(sys.argv) > 2 else "lift_left"
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 150
    agent, kind = load_agent(str(CKPT / ck), "cuda")
    model = agent._model
    is_lift = task.startswith("lift")
    pos = {"lift_center": 0, "lift_left": 1, "lift_right": 2, "lift_far_left": 3, "lift_far_right": 4}.get(
        task, -1)
    env = SO101LiftEnv(None, "dense", "delta_end_effector", True, True, pos, 0) if is_lift else \
        SO101ReachEnv(None, "dense", "delta_end_effector", True, True, pos)
    expert = ROOT / "data/expert" if (ROOT / "data/expert").exists() else Path(
        "/mnt/idlab-nas/users/charles/robo-arm-fbcpr/data/expert")
    stem = {"lift_far_left": "lift_farleft", "lift_far_right": "lift_farright"}.get(task, task)
    refs = load_expert_episodes(expert / f"expert_{stem}.npz", 2, 60)
    rng = np.random.default_rng(0)
    zs = {"random0": rng.standard_normal(model.cfg.archi.z_dim), "random1": rng.standard_normal(
        model.cfg.archi.z_dim), "random2": rng.standard_normal(model.cfg.archi.z_dim)}
    # z's that are computable without the replay buffer: goal / trajmean / random (reward needs the buffer)
    allz = baseline_zs(agent, model, refs, "cuda", None, task.split("_"), env, seed=0)
    zs.update({k: allz[k] for k in ("goal", "trajmean") if k in allz})

    for name, z in zs.items():
        z = np.asarray(z, dtype=np.float64)
        z = np.sqrt(model.cfg.archi.z_dim) * z / np.linalg.norm(z)
        rows = []
        for sd in (11, 12, 13, 14):
            obs, _info = env.reset(seed=sd)
            start_h = float(env.object_start_height) if is_lift else 0.0
            goal = np.asarray(env.dynamic_goal_pos, dtype=np.float64)
            zt = torch.as_tensor(z.reshape(1, -1), dtype=torch.float32, device="cuda")
            lifts, dzs, ees = [], [], []
            for _ in range(steps):
                o = torch.as_tensor(np.asarray(obs, dtype=np.float32).reshape(1, -1), dtype=torch.float32,
                                    device="cuda")
                with torch.no_grad():
                    act = model.act(o, zt, mean=True).cpu().numpy()[0]
                obs, _r, term, trunc, _i = env.step(act)
                if is_lift:
                    cz = float(env.data.xpos[env.target_cube_id][2])
                    lifts.append(cz - start_h)
                    dzs.append(abs(cz - float(goal[2])))
                else:
                    ees.append(float(np.linalg.norm(env.data.site_xpos[env.gripper_site_id] - goal)))
                if term or trunc:
                    break
            if is_lift:
                lift, dz = max(lifts), min(dzs)
                strict = ramp(lift, 0.03, 0.07) * ramp(-dz, -0.07, -0.03)
                p1 = ramp(lift, 0.0, 0.10) * ramp(0.30 - dz, 0.0, 0.30)
                p2 = ramp(lift, 0.0, 0.20) * ramp(0.40 - dz, 0.0, 0.40)
                rows.append((lift, dz, strict, p1, p2))
            else:
                d = min(ees)
                strict = ramp(0.07 - d, 0.0, 0.04)
                p1 = ramp(0.45 - d, 0.0, 0.45)
                p2 = p1
                rows.append((float("nan"), d, strict, p1, p2))
        arr = np.array(rows, dtype=np.float64)
        a = np.nanmean(arr, axis=0)
        print(f"{name:10s} max_lift {a[0]:6.3f}  min|dz| {a[1]:6.3f}   hold strict {a[2]:.3f}  "
              f"progress10 {a[3]:.3f}  progress20 {a[4]:.3f}   per-seed strict "
              + " ".join(f"{v:.3f}" for v in arr[:, 2]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
