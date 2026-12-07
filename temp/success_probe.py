"""
One-off success-rate probe (temp/ per AGENTS.md) for the trained SO-101 policies.

Mirrors src/train.py:evaluate() — same VecNormalize stats, deterministic actions, evaluate=True,
random cube positions — but renders nothing and scores each episode with the env's own criteria:

  lift  -> primary success (audit C5 v2) = any step where is_lifted
           (cube_z - object_start_height > 0.05) and the xyz distance ||cube - goal|| < 0.05.
           The legacy z-only predicate (|cube_z - goal_z| < 0.05) is printed alongside as
           legacy_zonly_success for one transition pass, then dropped.
           Secondary (the curriculum's own definition, :604 + latch :452-456) = still held high at
           the moment the episode ends: z_height_achieved AND final cube_z > base_z + 0.05.
  reach -> success = min ||ee_pos - dynamic_goal_pos|| < 0.05 (the sparse-reward threshold,
           src/environment.py:809-811).

    cd src && CUDA_VISIBLE_DEVICES=2 MUJOCO_GL=egl ../.venv/bin/python ../temp/success_probe.py --task lift --episodes 20
    cd src && CUDA_VISIBLE_DEVICES=2 MUJOCO_GL=egl ../.venv/bin/python ../temp/success_probe.py --task lift \\
        --model-label farleft --forced-cube-pos 4 --episodes 20        # one pinned spawn position
"""

# ruff: noqa: E402  (the sys.path shim must run before the repo's flat imports, same as src/train_rnd.py:21)

from __future__ import annotations

import argparse
import os
import sys
from typing import Any

import imageio

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(SRC, "src"))

import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import train  # pyright: ignore[reportMissingImports]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="lift", choices=["lift", "reach"])
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--render", action="store_true",
                   help="also record each episode to ../renders/<task><label>_ep<i>_rew<r>_success<0|1>.mp4")
    p.add_argument("--label", default="final", help="suffix tagging which run these videos came from")
    p.add_argument("--model-label", default="", metavar="SUFFIX",
                   help="suffix on the saved model/stats names, matching run_rl.py --model-label "
                        "(e.g. center -> models/tqc_so101_lift_center.zip + vec_normalize_lift_center.pkl)")
    p.add_argument("--forced-cube-pos", type=int, default=None,
                   help="pin the cube spawn: 0 center / 1 left / 2 right / 3 far left / 4 far right, "
                        "-1 randomize (default: whatever train.CONFIG says)")
    args = p.parse_args()

    cfg = train.CONFIG
    cfg["TASK"] = args.task
    if args.forced_cube_pos is not None:
        cfg["FORCED_CUBE_POSITION"] = args.forced_cube_pos
    suffix = f"_{args.model_label}" if args.model_label else ""
    cfg["MODEL_PATH"] = os.path.join(cfg["CHECKPOINT_DIR"], f"{cfg['ALGO'].lower()}_so101_{args.task}{suffix}.zip")
    cfg["STATS_PATH"] = os.path.join(cfg["CHECKPOINT_DIR"], f"vec_normalize_{args.task}{suffix}.pkl")
    print(f"model={cfg['MODEL_PATH']}  forced_cube_pos={cfg['FORCED_CUBE_POSITION']} "
          f"(0 center / 1 left / 2 right / 3 farleft / 4 farright / -1 random)")

    EnvClass = train.make_env_class(args.task)

    def make_eval_env():
        return EnvClass(render_mode="rgb_array" if args.render else None, reward_type="dense",
                        control_mode=cfg["CONTROL_MODE"], evaluate=True,
                        forced_cube_pos_idx=cfg["FORCED_CUBE_POSITION"])

    env_ = DummyVecEnv([make_eval_env])
    if os.path.exists(cfg["STATS_PATH"]):
        env = VecNormalize.load(cfg["STATS_PATH"], env_)
        env.training = False
        env.norm_reward = False
        print(f"🔄 Loaded normalization stats from {cfg['STATS_PATH']}")
    else:
        env = env_
        print(f"⚠️ No stats at {cfg['STATS_PATH']}")

    model = train.get_model_class(cfg["ALGO"]).load(cfg["MODEL_PATH"])
    max_steps = env_.get_attr("max_episode_steps")[0]

    is_lift = args.task == "lift"

    rewards: list[float] = []
    successes: list[bool] = []
    successes_zonly: list[bool] = []
    held_high: list[bool | None] = []
    extras: list[tuple[float, float]] = []

    for ep in range(args.episodes):
        obs = env.reset()
        # The SO-101 bookkeeping we score with (data, target_cube_id, dynamic_goal_pos,
        # z_height_achieved) lives on the unwrapped env, which VecEnv types as the bare gymnasium Env.
        base: Any = env.envs[0].unwrapped

        total, min_goal_dist, max_lift = 0.0, float("inf"), 0.0
        lifted_at_goal = False
        lifted_at_goal_zonly = False
        frames: list[Any] = []
        for _ in range(max_steps + 10):
            action, _ = model.predict(np.asarray(obs), deterministic=True)
            obs, rewards_, dones, _ = env.step(action)
            total += float(rewards_[0])

            if args.render:
                frame = env.envs[0].render()
                if frame is not None:
                    frames.append(frame)

            if is_lift:
                cube_pos = base.data.xpos[base.target_cube_id]
                goal_z = base.dynamic_goal_pos[2]
                max_lift = max(max_lift, float(cube_pos[2] - base.object_start_height))
                lifted_at_goal |= bool((cube_pos[2] - base.object_start_height > 0.05) and
                                       float(np.linalg.norm(cube_pos - base.dynamic_goal_pos)) < 0.05)
                lifted_at_goal_zonly |= bool((cube_pos[2] - base.object_start_height > 0.05) and
                                             abs(cube_pos[2] - goal_z) < 0.05)
                watch_pos = cube_pos
            else:
                watch_pos = base.data.site_xpos[base.gripper_site_id]
            min_goal_dist = min(min_goal_dist, float(np.linalg.norm(watch_pos - base.dynamic_goal_pos)))

            if dones[0]:
                break

        if is_lift:
            final_z = float(base.data.xpos[base.target_cube_id][2])
            held_high_at_end = bool(base.z_height_achieved and final_z > base.base_pos_world[2] + 0.05)
            ok = lifted_at_goal
            held_high.append(held_high_at_end)
        else:
            ok = bool(min_goal_dist < 0.05)
            held_high.append(None)

        rewards.append(total)
        successes.append(ok)
        successes_zonly.append(bool(lifted_at_goal_zonly) if is_lift else bool(ok))
        extras.append((max_lift, min_goal_dist))
        lift_txt = f"{max_lift * 1000:6.1f}mm" if is_lift else "     -  "
        print(f"  ep {ep:>2}  reward {total:8.2f}  success {int(ok)}  "
              f"held_high_at_end {int(held_high[-1]) if held_high[-1] is not None else -1}  "
              f"max_lift {lift_txt}  min_goal_dist {min_goal_dist * 1000:6.1f}mm")

        if args.render and frames:
            out_dir = os.path.join(SRC, "renders")
            path = os.path.join(out_dir, f"{args.task}{args.label}_ep{ep}_rew{total:.0f}_success{int(ok)}.mp4")
            try:
                os.makedirs(out_dir, exist_ok=True)
                imageio.mimsave(path, frames, fps=30)
                print(f"    🎬 {path}  ({len(frames)} frames)")
            except OSError as exc:
                print(f"    ⚠️ could not write {path}: {exc}")

    arr = np.asarray(extras, dtype=np.float64)
    print(f"\n{args.task}: success rate {sum(successes)}/{len(successes)} = "
          f"{100.0 * np.mean(successes):.0f}%  |  mean reward {np.mean(rewards):.2f} "
          f"(min {min(rewards):.2f} / max {max(rewards):.2f})")
    if is_lift:
        n_high = sum(1 for h in held_high if h)
        print(f"mean max lift {np.nanmean(arr[:, 0]) * 1000:.1f}mm  "
              f"mean min cube->goal {np.nanmean(arr[:, 1]) * 1000:.1f}mm  "
              f"| held_high_at_end {n_high}/{len(successes)}  "
              f"| legacy z-only success {sum(successes_zonly)}/{len(successes)} (C5 transition)")
    else:
        print(f"mean min ee->goal {np.nanmean(arr[:, 1]) * 1000:.1f}mm")
    env.close()


if __name__ == "__main__":
    main()
