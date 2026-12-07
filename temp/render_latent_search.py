#!/usr/bin/env python
"""render_latent_search.py — side-by-side videos: expert replay vs the latent-searched z vs the reward-search z.

Two videos per (checkpoint, task):

  <ckpt>_<task>_align.mp4   the rollouts the align cost is actually measured on: every panel starts from the
                              expert episode's own initial state (the same restore the search uses), the left
                              panel replays the expert's stored actions (verified bit-exact against the stored
                              observations), the other panels roll the same start with a fixed z. The printed
                              number is the running align cost 1 - mean_t cos(B(s_t), B(g_t)), i.e. exactly the
                              search objective, so you can see when it is low and whether the arm really follows.

  <ckpt>_<task>_eval.mp4    the evaluation protocol (ordinary seeded reset, focus 0, full episode), which is
                              what the dense-reward comparison numbers came from.

Run from src/ (the repo's flat-import convention), EGL for offscreen rendering:
    cd src && CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl ../.venv/bin/python ../temp/render_latent_search.py
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from typing import Any

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(HERE, "..", "src"))
sys.path.insert(0, SRC)

# the sys.path shim above cannot be seen by a running ruff/pyright server, so the shimmed import block is
# left unsorted on purpose (same convention as src/train_rnd.py:21 and the other temp/ drivers).
# ruff: noqa: I001
import imageio  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import fb_train  # pyright: ignore[reportMissingImports]  # noqa: E402  (resolve_target_pos_idx)
from environment import SO101LiftEnv, SO101ReachEnv  # pyright: ignore[reportMissingImports]  # noqa: E402
from latent_search.so101_latent_search import (  # pyright: ignore[reportMissingImports]  # noqa: E402
    EXPERT_STEM,
    AlignProblem,
    load_agent,
    load_expert_episodes,
    make_eval_env,
    restore_episode_start,
    select_start_mode,
)
from latent_search.vendor.model.bfm_align import embed  # pyright: ignore[reportMissingImports]  # noqa: E402

METHOD_LABEL = {
    "expert": "expert replay (stored actions)",
    "search": "LATENT SEARCH z",
    "search_mean_z": "LATENT SEARCH pop-mean z",
    "reward": "REWARD SEARCH z (current)",
    "goal": "goal_inference z",
    "trajmean": "mean B of traj z",
    "random": "random z",
    "seq_best": "SEQ SEARCH best",
    "seq_mu": "SEQ SEARCH pop-mean",
    "seq_start": "SEQ start (unit B of frames)",
}


def out_name(out_dir: str, prefix: str, task: str, kind: str, ckpt: str) -> str:
    """Clip file name. With --prefix the task is already the folder name (the by-task layout the operator
    asked for), so name by kind + checkpoint and the clips sort by kind; without it fall back to the flat
    ``<ckpt>_<task>_<kind>.mp4`` scheme used by the first video batch."""
    return os.path.join(out_dir, f"{prefix}_{kind}_{ckpt}.mp4" if prefix else f"{ckpt}_{task}_{kind}.mp4")


def make_render_env(task: str, focus_idx: int) -> Any:
    """make_eval_env (src/latent_search/so101_latent_search.py:381) but with an rgb_array renderer."""
    parts = task.split("_")
    if "reach" in parts[0]:
        return SO101ReachEnv(render_mode="rgb_array", reward_type="dense", control_mode="delta_end_effector",
                             fb_train=True, evaluate=True)
    return SO101LiftEnv(render_mode="rgb_array", reward_type="dense", control_mode="delta_end_effector",
                        fb_train=True, evaluate=True, forced_cube_pos_idx=fb_train.resolve_target_pos_idx(parts),
                        forced_cube_focus_idx=focus_idx)


def capture(env: Any, obs: np.ndarray, steps: int, device: str, model: Any,
            z: np.ndarray | None = None, actions: np.ndarray | None = None,
            render: bool = True, z_scale: float = 1.0) -> tuple[list, list]:
    """Roll `steps` steps; returns (frames, observation sequence). frames is empty when render=False.

    `z` is either a single latent (z_dim,) held for the whole rollout, or a per-step sequence (S, z_dim) whose
    last entry is held after the window ends (the same convention so101_seq_search.eval_seq evaluates with).
    `z_scale` converts a unit-norm LSO sequence into metamotivo's project_z radius sqrt(z_dim); the single-z
    latents from the ES run are already at that radius, so they use 1.0.
    """
    frames, seq = [], [np.asarray(obs, dtype=np.float64)]
    zt = None
    if z is not None:
        zt = torch.as_tensor(np.asarray(z, dtype=np.float64) * z_scale, dtype=torch.float32, device=device)
        if zt.ndim == 1:
            zt = zt.reshape(1, -1)
    for t in range(steps):
        if render:
            frames.append(np.asarray(env.render()))
        if actions is not None:
            action = np.asarray(actions[t], dtype=np.float64)
        else:
            if zt is None:
                raise ValueError("capture needs either z or actions")
            zrow = zt if zt.shape[0] == 1 else zt[min(t, zt.shape[0] - 1):min(t, zt.shape[0] - 1) + 1]
            with torch.no_grad():
                action = model.act(torch.as_tensor(obs, dtype=torch.float32, device=device).reshape(1, -1),
                                   zrow, mean=True).cpu().numpy()[0]
        obs, _r, term, trunc, _i = env.step(action)
        seq.append(np.asarray(obs, dtype=np.float64))
        if term or trunc:
            break
    return frames, seq


def running_cost(model: Any, seq: list[np.ndarray], bg: np.ndarray, device: str) -> list[float]:
    """1 - mean_{t<=i} cos(B(s_t), B(g_t)) at every frame: the search objective, revealed step by step."""
    b = embed(model, np.asarray(seq, dtype=np.float64), device)
    n = min(len(b), len(bg))
    cos = np.sum(b[:n] * bg[:n], axis=1) / (np.linalg.norm(b[:n], axis=1) * np.linalg.norm(bg[:n], axis=1) + 1e-12)
    return [float(1.0 - np.mean(cos[: i + 1])) for i in range(n)]


def label(frame: np.ndarray, text: str) -> np.ndarray:
    img = Image.fromarray(frame)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, img.width, 24], fill=(0, 0, 0))
    d.text((8, 5), text, fill=(255, 255, 255))
    return np.asarray(img)


def episode_verdict(env, seq: list[np.ndarray], is_lift: bool) -> tuple[bool, str]:
    """The env's own success condition evaluated over the frames just recorded, so a clip can say out loud
    whether it lifted the cube.

    lift  : `dist_from_table > 0.05` and `dist_z < 0.05` (`src/environment.py:547`, `:550`) — the cube 5 cm above
            its start height AND within 5 cm of the goal height, on some step. The fb_obs cube blocks are
            **base-relative** (`obs[31]`/`obs[49]` read 0.0119 at reset while the world z is 0.4119, and
            `object_start_height = base z + 0.01 = 0.41` is absolute), so add `base_pos_world[2]` back.
    reach : end effector within 5 cm of the goal, from the same relative-position layout the env's reward uses
            (`src/environment.py:834-839`, `:810-811`).
    """
    o = np.asarray(seq, dtype=np.float64)
    goal = np.asarray(env.dynamic_goal_pos, dtype=np.float64)
    base_z = float(np.asarray(env.base_pos_world, dtype=np.float64)[2])
    if is_lift:
        start_h = float(env.object_start_height)
        za, zb = o[:, 31] + base_z, o[:, 49] + base_z   # IDX_CUBE_A_Z_REL / IDX_CUBE_B_Z_REL (:507-508)
        lift = np.maximum(za, zb) - start_h
        dz = np.minimum(np.abs(za - goal[2]), np.abs(zb - goal[2]))
        hit = (lift > 0.05) & (dz < 0.05)
        return bool(hit.any()), (f"lift {1000 * float(lift.max()):5.0f}mm  goal {1000 * float(dz.min()):5.0f}mm  "
                                 f"lifted+at-goal {100 * float(hit.mean()):4.1f}% of steps")
    base = np.asarray(env.base_pos_world, dtype=np.float64)
    d = np.linalg.norm(o[:, 12:15] - (goal - base), axis=1)
    hit = d < 0.05
    return bool(hit.any()), f"ee-goal {1000 * float(d.min()):5.0f}mm  reached {100 * float(hit.mean()):4.1f}% of steps"


def video(path: str, panels: list[list[np.ndarray]], names: list[str], costs: list[list[float]], fps: int) -> None:
    n = min(len(p) for p in panels)
    frames = []
    for i in range(n):
        row = []
        for k, panel in enumerate(panels):
            txt = names[k]
            if costs[k]:
                txt += f"   align cost {costs[k][min(i, len(costs[k]) - 1)]:.3f}"
            row.append(label(panel[i], txt))
        frames.append(np.hstack(row))
    imageio.mimsave(path, frames, fps=fps)
    # the real stacked shape (the old label multiplied the panel height by the panel count and printed nonsense
    # like "3840x2880" for a 3840x480 six-panel clip)
    print(f"   wrote {path}  ({n} frames, {frames[0].shape[1]}x{frames[0].shape[0]} px, {len(panels)} panels)",
          flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", nargs="+", default=["fb_best", "fb_latest", "fbcpr_best", "fbcpr_latest"])
    p.add_argument("--tasks", nargs="+", default=["lift_center", "lift_left", "lift_right",
                                                  "lift_far_left", "lift_far_right", "reach"])
    p.add_argument("--phase", default="search_es", help="sweep phase directory name under logs/latent_search")
    p.add_argument("--seq-phase", default="", help="sequence phase (e.g. search_seq) to add the seq_best / seq_mu / "
                                                  "seq_start panels from; empty = single-z only")
    p.add_argument("--snap", default="ckpt_snapshot", help="checkpoint snapshot directory under "
                                                          "logs/latent_search; it is also the prefix the sweep "
                                                          "run dirs use (e.g. ckpt_v2 -> ckpt_v2__fb_best)")
    p.add_argument("--expert-dir", default="/mnt/idlab-nas/users/charles/robo-arm-fbcpr/data/expert")
    p.add_argument("--out", default="../renders/latent_by_task")
    p.add_argument("--prefix", default="", help="name the file <prefix>_<kind>_<ckpt>.mp4 instead of "
                                                "<ckpt>_<task>_<kind>.mp4 — use it when the task is already the "
                                                "folder name, so the clips sort by kind")
    p.add_argument("--align-steps", type=int, default=120, help="steps in the align video (the cost itself is "
                                                                "measured over the first --ref-steps of them)")
    p.add_argument("--ref-steps", type=int, default=60, help="expert frames the search objective used")
    p.add_argument("--eval-steps", type=int, default=200)
    p.add_argument("--eval-seed", type=int, default=1000, help="same seed the eval episodes used")
    p.add_argument("--eval-episodes", type=int, default=10, help="render this many held-out episodes PER CELL, each "
                                                 "as its own clip — the old single clip showed only episode 0, and "
                                                 "on lift almost nothing succeeds there")
    p.add_argument("--keep-failed-episodes", action="store_true", help="also write clips in which NO method "
                                                 "succeeded (default: skip them, so the folder holds watchable "
                                                 "lifts rather than 160 failures)")
    p.add_argument("--methods", nargs="+", default=["search", "reward", "goal"])
    p.add_argument("--ref-episodes", type=int, default=2, help="references the search used (for the printed "
                                                                "mean cost); the video shows the first one")
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--videos", choices=["align", "eval", "both"], default="both",
                   help="which video to write; the driver uses one process per video because MuJoCo's EGL "
                        "renderer core-dumps after a few create/close cycles in one process")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    root = os.path.abspath(os.path.join(HERE, "..", "logs", "latent_search"))
    out_dir = os.path.join(HERE, args.out)
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError as exc:
        print(f"cannot create {out_dir}: {exc}")
        return
    snap_name = os.path.basename(args.snap.rstrip("/"))
    snap = os.path.join(root, snap_name)

    for c in args.ckpts:
        ckpt_dir = os.path.join(snap, c)
        agent, kind = load_agent(ckpt_dir, args.device)
        model = agent._model
        print(f"\n### {c} ({kind})", flush=True)
        for task in args.tasks:
            npz = os.path.join(root, args.phase, f"{snap_name}__{c}", task, "search_best.npz")
            if not os.path.isfile(npz):
                print(f"   SKIP {task}: no {npz}", flush=True)
                continue
            SGL = float(np.sqrt(model.cfg.archi.z_dim))
            zs: dict[str, tuple[np.ndarray, float]] = {}
            with np.load(npz) as d:
                zs.update({str(n): (z, 1.0) for n, z in zip(d["z_names"], d["z_all"], strict=True)})
                searched_cost = float(np.atleast_1d(d["cost"])[0])
            seq_costs: dict[str, float] = {}
            if args.seq_phase:
                seq_npz = os.path.join(root, args.seq_phase, f"{snap_name}__{c}", task, "seq_best.npz")
                if not os.path.isfile(seq_npz):
                    print(f"   no sequence file for {task} ({seq_npz}); rendering single-z methods only", flush=True)
                else:
                    with np.load(seq_npz) as d:
                        zs["seq_best"] = (d["z"].astype(np.float64), SGL)      # unit sphere -> scaled at act time
                        zs["seq_mu"] = (d["z_mu"].astype(np.float64), SGL)
                        zs["seq_start"] = (d["start_mu"].astype(np.float64), SGL)
                    try:
                        with open(os.path.join(root, args.seq_phase, f"{snap_name}__{c}", task, "eval.csv"),
                                  newline="") as fh:
                            seq_costs = {str(r["z"]): float(r["align_cost"]) for r in csv.DictReader(fh)}
                    except (OSError, KeyError, ValueError) as exc:
                        print(f"   could not read the sequence eval.csv: {exc}", flush=True)
            # a requested method with no z in the run (no sequence file, or a row that run never scored) would
            # crash the panel loop with KeyError, so drop it here and say so. Local variable on purpose: writing
            # back to args.methods would silently narrow the panels for every later task of this checkpoint.
            methods = [m for m in args.methods if m in zs]
            if len(methods) != len(args.methods):
                print(f"   {task}: no latents for {[m for m in args.methods if m not in zs]}; rendering {methods}",
                      flush=True)

            # ---- align video: start from the expert's own initial state, replay vs fixed z
            expert_path = os.path.join(args.expert_dir, f"expert_{EXPERT_STEM.get(task, task)}.npz")
            refs = load_expert_episodes(expert_path, args.ref_episodes, args.align_steps)
            ep = refs[0]
            bg = embed(model, ep.ref_obs, args.device)
            if args.videos in ("align", "both"):
                # sweep-consistent numbers: score every method on the SAME references and the SAME horizon the
                # search used (--ref-steps, not the longer video horizon), so these costs match eval.csv.
                refs_score = load_expert_episodes(expert_path, args.ref_episodes, args.ref_steps)
                problem = AlignProblem(agent, refs_score,
                                       [make_eval_env(task, refs_score[i % len(refs_score)].focus_idx)
                                        for i in range(len(refs_score))], args.device)
                sweep_cost = {key: float(problem.score(np.repeat(zs[key][0].reshape(1, -1), 1, axis=0)).cost[0])
                              for key in methods if zs[key][0].ndim == 1}
                sweep_cost.update({k: v for k, v in seq_costs.items() if k in methods})
                # ONE rendering env per process: MuJoCo's EGL renderer segfaults after a few create/close cycles
                # in one process (measured: renderers 0-3 fine, the 4th core-dumps), and the driver asks for one
                # video per process.
                env = make_render_env(task, ep.focus_idx)
                mode, seed, resid = select_start_mode(env, ep, reset_seeds=12)
                panels, names, costs = [], [], []
                for key in ["expert"] + methods:
                    obs = restore_episode_start(env, ep, mode, seed)
                    if key == "expert":
                        frames, seq = capture(env, obs, ep.steps, args.device, model, actions=ep.actions)
                    else:
                        frames, seq = capture(env, obs, ep.steps, args.device, model, z=zs[key][0],
                                              z_scale=zs[key][1])
                    panels.append(frames)
                    costs.append(running_cost(model, seq, bg, args.device))
                    names.append(METHOD_LABEL[key])
                    checked = costs[-1][min(args.ref_steps, len(costs[-1])) - 1] if costs[-1] else float("nan")
                    print(f"   {task} align-view {key:12s} frames {len(frames):3d} cost vs shown ref over "
                          f"{len(costs[-1])} frames {costs[-1][-1]:.3f} (first {args.ref_steps}: "
                          f"{checked:.3f})   search horizon, mean of {len(refs_score)} refs: "
                          f"{sweep_cost.get(key, float('nan')):.3f}   npz best {searched_cost:.3f}", flush=True)
                video(out_name(out_dir, args.prefix, task, "align", c), panels, names, costs, args.fps)
                env.close()

            # ---- eval videos: the protocol the dense-reward numbers came from, ONE CLIP PER EPISODE so a lift
            # can actually be seen. Each panel says SUCCESS / NO LIFT plus the measured lift height and the
            # distance to goal, from the env's own predicates.
            if args.videos in ("eval", "both"):
                env = make_render_env(task, 0)
                steps = min(args.eval_steps, 100 if "reach" in task else 200)
                is_lift = "lift" in task
                hits: dict[str, list[int]] = {key: [] for key in methods}
                print(f"   {c} {task}: rendering {args.eval_episodes} held-out episodes, one clip each", flush=True)
                for ep_i in range(args.eval_episodes):
                    panels, names = [], []
                    ep_ok = False
                    oks: dict[str, bool] = {}
                    for key in methods:
                        obs = env.reset(seed=args.eval_seed + ep_i)[0]
                        frames, seq = capture(env, np.asarray(obs), steps, args.device, model, z=zs[key][0],
                                              z_scale=zs[key][1])
                        ok, detail = episode_verdict(env, seq, is_lift)
                        ep_ok = ep_ok or ok
                        oks[key] = ok
                        if ok:
                            hits[key].append(ep_i)
                        panels.append(frames)
                        names.append(f"{METHOD_LABEL[key]}  {'SUCCESS' if ok else 'no success'}  {detail}")
                    ok_word = "LIFT" if is_lift else "REACH"
                    print(f"   {c} {task} ep{ep_i} (seed {args.eval_seed + ep_i}): "
                          + "  ".join(f"{k}={ok_word if oks[k] else 'no'}" for k in methods), flush=True)
                    # costs=[] keeps the overlay to the verdict line instead of an align cost
                    if ep_ok or args.keep_failed_episodes:
                        video(out_name(out_dir, args.prefix, task, f"eval_ep{ep_i}", c), panels, names,
                              [[] for _ in panels], args.fps)
                print(f"   {c} {task}: successful episode indices per method (seeds "
                      f"{args.eval_seed}..{args.eval_seed + args.eval_episodes - 1}):", hits, flush=True)
                try:
                    with open(os.path.join(out_dir, f"_success_{snap_name}_{c}_{task}.json"), "w") as fh:
                        json.dump({"task": task, "ckpt": c, "eval_seed": args.eval_seed,
                                   "episodes": args.eval_episodes, "success_episodes": hits}, fh, indent=1)
                except OSError as exc:
                    print(f"   could not write the success summary: {exc}", flush=True)
        print(f"   {c} done {time.strftime('%H:%M:%S')}", flush=True)
    print("\n=== success summary for this run ===", flush=True)
    for f in sorted(os.listdir(out_dir)):
        if f.startswith("_success_") and ".json" in f:
            try:
                with open(os.path.join(out_dir, f)) as fh:
                    d = json.load(fh)
            except OSError:
                continue
            good = {k: v for k, v in d["success_episodes"].items() if v}
            print(f"   {d['ckpt']:13s} {d['task']:14s} {sum(len(v) for v in d['success_episodes'].values())}"
                  f"/{args.eval_episodes * len(d['success_episodes'])} successful  {good}", flush=True)


if __name__ == "__main__":
    main()
