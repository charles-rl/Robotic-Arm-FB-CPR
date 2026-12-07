"""
Success-rate probe for the FB / FB-CPR checkpoints (temp/ per AGENTS.md).

`Workspace.eval` in src/fb_train.py:429 only reports the mean dense FB reward over
`num_eval_episodes` (10 in the real runs) and never a success rate, so those numbers say nothing about
whether the policy actually lifts the cube. This script runs the SAME goal-inference + policy-action
loop as `Workspace.eval` (env built identically, `z` from `Workspace.reward_inference`, actions from
`agent.act(..., mean=True)`), but scores every episode with the env's own predicates, copied from
temp/success_probe.py:

  lift  -> success (v2, audit C5) = any step with (cube_z - object_start_height > 0.05) AND
           ||cube_pos - dynamic_goal_pos|| < 0.05 (xyz, not z-only)
           legacy_zonly_success = the pre-C5 predicate (above-start AND |cube_z - goal_z| < 0.05),
           printed alongside for one transition pass, then dropped
           secondary = held_high_at_end (the curriculum gate): z_height_achieved and
           final cube_z > base_pos_world[2] + 0.05
  reach -> success = min ||site_xpos[gripper_site_id] - dynamic_goal_pos|| < 0.05

Reward printed here is the env's dense fb-scale reward (~10/step max), i.e. the same scale as the
`<task>: {'reward': ...}` lines in the training logs.

Audit C3 (was a deliberate deviation, now reverted): `z` is inferred PER EPISODE, after that
episode's reset, exactly as `Workspace.eval` does. Reach goals are resampled every reset and the
65-d fb_obs carries no goal, so a fixed z can only encode one goal — inferring once per task (and
pre-reset, with dynamic_goal_pos = [0,0,0]) made every reach number in this probe an artefact.
`--z-per-episode` is kept as a deprecated no-op for old command lines; per-episode is now the
default for every task. Episode resets are seeded (`1000 + ep` offset by `--seed`) so passes pair.
Note the exact per-episode lift goal height is not in the buffer; inference uses the C4 band+xy
reward, which is why per-episode inference matters for lift too.

    cd src && CUDA_VISIBLE_DEVICES=2 MUJOCO_GL=egl ../.venv/bin/python ../temp/fb_success_probe.py \
        --work-dir /mnt/idlab-nas/users/charles/robo-arm-fbcpr/checkpoints/fb_offline_ref \
        --dataset-root /mnt/idlab-nas/users/charles/robo-arm-fbcpr/data/fb --episodes 30

    # FB-CPR checkpoints need --cpr (FBcprAgent.load, not FBAgent.load)
"""

# ruff: noqa: E402, I001  (the sys.path shim must run before the repo's flat imports, same as
# temp/success_probe.py — the shim splits the import block, which is what I001 reports)

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, cast

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(SRC, "src"))

import imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import fb_train as F  # pyright: ignore[reportMissingImports]  # noqa: E402
from environment import SO101LiftEnv, SO101ReachEnv  # pyright: ignore[reportMissingImports]  # noqa: E402
from fb_train import TrainConfig, Workspace, resolve_target_pos_idx  # pyright: ignore[reportMissingImports]  # noqa: E402
from metamotivo.fb import FBAgent  # noqa: E402
from metamotivo.fb_cpr import FBcprAgent  # noqa: E402
from metamotivo.nn_models import eval_mode  # noqa: E402


def make_eval_env(task: str, render: bool) -> Any:
    """Identical to the env construction inside Workspace.eval (src/fb_train.py:432-455)."""
    task_parts = task.split("_")
    render_mode = "rgb_array" if render else None
    if "reach" in task_parts[0]:
        return SO101ReachEnv(render_mode=render_mode, reward_type="dense",
                             control_mode="delta_end_effector", fb_train=True, evaluate=True)
    if "lift" in task_parts[0]:
        return SO101LiftEnv(render_mode=render_mode, reward_type="dense",
                            control_mode="delta_end_effector", fb_train=True, evaluate=True,
                            forced_cube_pos_idx=resolve_target_pos_idx(task_parts),
                            forced_cube_focus_idx=0)
    raise ValueError(f"Unknown eval task {task!r}: the name must start with 'reach' or 'lift'")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--work-dir", required=True, help="directory holding 'best checkpoint' / 'checkpoint'")
    p.add_argument("--checkpoint", default="best checkpoint")
    p.add_argument("--cpr", action="store_true", help="load with FBcprAgent instead of FBAgent")
    p.add_argument("--dataset-root", required=True, help="same root the run trained on")
    p.add_argument("--tasks", nargs="*", default=None,
                   help="default: the run's own eval_tasks from config.json")
    p.add_argument("--episodes", type=int, default=30, help="episodes per lift task")
    p.add_argument("--reach-episodes", type=int, default=None, help="episodes for the reach task "
                                                                    "(default: --episodes)")
    p.add_argument("--num-inference-samples", type=int, default=50_000)
    p.add_argument("--z-per-episode", action="store_true",
                   help="deprecated no-op: per-episode z inference is now the default (audit C3)")
    p.add_argument("--render", action="store_true", help="record episodes of each task (see --render-episodes)")
    p.add_argument("--render-episodes", type=int, default=3, help="how many leading episodes to record")
    p.add_argument("--render-episode-ids", default="",
                   help="comma-separated episode indices to record; overrides --render-episodes. Use it after a "
                        "numbers-only pass names the episodes you want: with --seed fixed the run reproduces, so "
                        "the same index behaves the same way again, and rendering 3 episodes instead of 40 is "
                        "what keeps the EGL renderer from segfaulting (rc=139)")
    p.add_argument("--success-only-render", action="store_true",
                   help="write only the clips whose episode succeeded (frames are still collected for all "
                        "--render-episodes, because success is only known at the end of the episode)")
    p.add_argument("--label", default="fb", help="tag for the rendered clip names")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    render_ids = {int(x) for x in args.render_episode_ids.split(",") if x.strip()}

    def want_render(ep: int) -> bool:
        return bool(args.render) and (ep in render_ids if render_ids else ep < args.render_episodes)

    # the checkpoint's own config is the source of truth for which tasks it was evaluated on
    cfg_path = Path(args.work_dir) / "config.json"
    saved = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    tasks = args.tasks or saved.get("eval_tasks") or ["reach", "lift_center", "lift_left",
                                                      "lift_right", "lift_far_left", "lift_far_right"]

    # Workspace.__init__ WRITES <work_dir>/config.json. Pointing it at a training run's directory
    # therefore overwrites that run's own config — which it did on 2026-12-06, when a 2-task smoke run
    # replaced the reference run's config.json and the next probe silently evaluated only 2 tasks.
    # The Workspace gets a scratch dir; the checkpoint is loaded from the real path by name.
    scratch = Path(tempfile.mkdtemp(prefix=f"fb_probe_{Path(args.work_dir).name}_"))
    cfg = TrainConfig(dataset_root=args.dataset_root, work_dir=str(scratch), device=args.device,
                      eval_tasks=tasks, num_eval_episodes=args.episodes,
                      num_inference_samples=args.num_inference_samples, use_wandb=False,
                      seed=args.seed, resume_from=None, resume_step=0)
    env_probe = SO101ReachEnv(fb_train=True, evaluate=True, control_mode="delta_end_effector")
    obs_dim = cast(int, env_probe.observation_space.shape and env_probe.observation_space.shape[0])
    act_dim = cast(int, env_probe.action_space.shape and env_probe.action_space.shape[0])
    del env_probe

    ws = Workspace(cfg, agent_cfg=F.create_agent(observation_dim=obs_dim, action_dim=act_dim,
                                                 device=cfg.device, compile=False, cudagraphs=False))
    ws.init_replay_buffer()
    ckpt = Path(args.work_dir) / args.checkpoint
    if not ckpt.exists():
        raise SystemExit(f"❌ no checkpoint at {ckpt}")
    ws.agent = (FBcprAgent if args.cpr else FBAgent).load(str(ckpt), device=cfg.device)
    print(f"📦 loaded {type(ws.agent).__name__} from {ckpt}")

    print(f"\n=== {args.work_dir} :: {args.checkpoint} :: {tasks} ===")
    table: list[tuple[str, int, int, float, float, float]] = []
    for task in tasks:
        n_ep = args.reach_episodes if (task.split("_")[0] == "reach" and args.reach_episodes) else args.episodes
        task_parts = task.split("_")
        is_lift = "lift" in task_parts[0]
        env: Any = make_eval_env(task, args.render)
        max_steps = int(getattr(env, "max_episode_steps", 200))
        # Audit C3: NO z here — z is inferred per episode below, after that episode's reset.

        successes: list[int] = []
        successes_zonly: list[int] = []
        rewards: list[float] = []
        lifts: list[float] = []
        dists: list[float] = []
        held: list[int] = []
        for ep in range(n_ep):
            observation, _ = env.reset(seed=args.seed + 1000 + ep)
            z = ws.reward_inference(task_parts, env).reshape(1, -1)
            total, min_dist, max_lift, lifted_at_goal, lifted_at_goal_zonly = 0.0, float("inf"), 0.0, False, False
            frames: list[Any] = []
            for _ in range(max_steps):
                with torch.no_grad(), eval_mode(ws.agent._model):
                    obs_t = torch.tensor(observation, device=ws.agent.device,
                                         dtype=torch.float32).reshape(1, -1)
                    action = ws.agent.act(obs=obs_t, z=z, mean=True).cpu().numpy()[0]
                observation, reward, terminated, truncated, _ = env.step(action)
                total += float(reward)

                if is_lift:
                    cube = env.data.xpos[env.target_cube_id]
                    dz = float(cube[2] - env.object_start_height)
                    max_lift = max(max_lift, dz)
                    # Audit C5 v2 (xyz) primary; legacy z-only kept alongside for the transition pass.
                    lifted_at_goal |= bool(
                        dz > 0.05 and float(np.linalg.norm(cube - env.dynamic_goal_pos)) < 0.05
                    )
                    lifted_at_goal_zonly |= bool(
                        dz > 0.05 and abs(float(cube[2] - env.dynamic_goal_pos[2])) < 0.05
                    )
                    watch = cube
                else:
                    watch = env.data.site_xpos[env.gripper_site_id]
                min_dist = min(min_dist, float(np.linalg.norm(watch - env.dynamic_goal_pos)))

                if want_render(ep):
                    frame = env.render()
                    if frame is not None:
                        frames.append(frame)
                if terminated or truncated:
                    break

            if is_lift:
                final_z = float(env.data.xpos[env.target_cube_id][2])
                held.append(int(bool(env.z_height_achieved and final_z > env.base_pos_world[2] + 0.05)))
                ok = int(lifted_at_goal)
            else:
                held.append(-1)
                ok = int(min_dist < 0.05)
            successes.append(ok)
            successes_zonly.append(int(lifted_at_goal_zonly) if is_lift else ok)
            rewards.append(total)
            lifts.append(max_lift)
            dists.append(min_dist)
            print(f"  ep {ep:>2}  reward {total:8.2f}  success {ok}  held_high_at_end {held[-1]}  "
                  f"max_lift {max_lift * 1000:6.1f}mm  min_goal_dist {min_dist * 1000:6.1f}mm")

            keep_clip = ok == 1 if args.success_only_render else True
            if want_render(ep) and frames and keep_clip:
                out = os.path.join(SRC, "renders", f"{task}_{args.label}_ep{ep}_rew{total:.0f}_success{ok}.mp4")
                try:
                    os.makedirs(os.path.dirname(out), exist_ok=True)
                    imageio.mimsave(out, frames, fps=30)
                    print(f"    🎬 {out}  ({len(frames)} frames)")
                except OSError as exc:
                    print(f"    ⚠️ could not write {out}: {exc}")
        env.close()

        n, s = len(successes), sum(successes)
        print(f"{task}: success rate {s}/{n} = {100.0 * s / n:.0f}%  |  mean reward {np.mean(rewards):.2f} "
              f"(min {min(rewards):.2f} / max {max(rewards):.2f})")
        if is_lift:
            print(f"   mean max lift {np.mean(lifts) * 1000:.1f}mm  mean min cube->goal "
                  f"{np.mean(dists) * 1000:.1f}mm  | held_high_at_end {sum(held)}/{n}  "
                  f"| legacy z-only success {sum(successes_zonly)}/{n} (C5 transition column)")
        else:
            print(f"   mean min ee->goal {np.mean(dists) * 1000:.1f}mm")
        table.append((task, s, n, float(np.mean(rewards)), float(np.mean(lifts) * 1000),
                      float(np.mean(dists) * 1000)))

    print("\n==== SUMMARY " + os.path.basename(args.work_dir.rstrip("/")) + " ====")
    for task, s, n, r, lf, d in table:
        print(f"{task:>15}: {s:>3}/{n:<3} = {100.0 * s / n:3.0f}%   reward {r:8.2f}   "
              f"max_lift {lf:7.1f}mm   min_goal {d:6.1f}mm")
    tot_s = sum(t[1] for t in table)
    tot_n = sum(t[2] for t in table)
    print(f"{'overall':>15}: {tot_s:>3}/{tot_n:<3} = {100.0 * tot_s / tot_n:3.0f}%")


if __name__ == "__main__":
    main()
