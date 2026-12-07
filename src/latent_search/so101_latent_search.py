#!/usr/bin/env python3
"""so101_latent_search.py -- search the FB / FB-CPR goal latent ``z`` so the frozen policy reproduces a
cached expert trajectory, then compare that ``z`` against the one ``src/fb_train.py`` gets from
``model.reward_inference`` (the "reward search" used by the live training runs).

Why: ``Workspace.eval`` (src/fb_train.py:406) picks every episode's latent with
``Workspace.reward_inference`` (src/fb_train.py:485) -- a closed-form weighted average of ``B(obs)`` over
50 000 transitions sampled from the offline dataset. The optimisers vendored here
(``vendor/crossembodiment/optim.py``) instead *search* the latent sphere directly for the z whose rollout
best matches a trajectory we already know is good (``$NAS/data/expert/expert_<task>[_<pos>].npz``, the
60 successful episodes per slot kept by ``temp/fb_cpr_train.py:roll_out_expert``).

Two separate questions, two separate protocols:

  SEARCH   cost(z) = 1 - mean_t cos(B(s_t^rollout), B(g_t^expert))   (vendor/model/bfm_align.py)
           every candidate slot starts at the expert episode's OWN frame-0 state, restored into MuJoCo
           from that episode's ``physics`` column (src/environment.py:247 stores qpos || qvel exactly so
           "the sim can be reset to this exact moment"). No seeding involved: identical start state, so
           the only difference between slots is z (common random numbers).
  EVAL     ordinary seeded episodes (env.reset(seed=...)), the env's own dense reward, scored exactly like
           fb_train.py:eval -> comparable with the wandb numbers (FB best avg 166.58, FB-CPR best 63.55)
           and with the TQC expert probes (~1300 lift / ~237 reach).

Run with CWD ``src/`` -- ``src/environment.py:22`` opens ``../simulation/scene.xml`` relative to the
*working directory*, and the repo's imports are flat. Example (one checkpoint, all six eval tasks):

    cd ~/Robotic-Arm-FB-CPR/src
    CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl OMP_NUM_THREADS=2 ../.venv/bin/python \
        latent_search/so101_latent_search.py \
        --ckpt /mnt/idlab-nas/users/charles/robo-arm-fbcpr/checkpoints/fb_offline_ref/"best checkpoint" \
        --out ../logs/latent_search
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

SRC = Path(__file__).resolve().parent.parent
if str(SRC) not in sys.path:            # this file lives in src/latent_search/, the repo imports are flat
    sys.path.insert(0, str(SRC))

import fb_train                                                          # noqa: E402, I001  (Workspace.reward_inference)
from environment import SO101LiftEnv, SO101ReachEnv                      # noqa: E402  pyright: ignore[reportMissingImports]
from latent_search.vendor.crossembodiment.geometry import project_z      # noqa: E402
from latent_search.vendor.crossembodiment.optim import single_latent_optimizer  # noqa: E402
from latent_search.vendor.crossembodiment.records import RunRecorder     # noqa: E402
from latent_search.vendor.crossembodiment.search import SearchLoop       # noqa: E402
from latent_search.vendor.model.bfm_align import cos_per_frame, embed    # noqa: E402
from metamotivo.buffers.buffers import DictBuffer                       # noqa: E402  (as src/fb_train.py:19)
from metamotivo.fb.agent import FBAgent                                  # noqa: E402
from metamotivo.fb_cpr.agent import FBcprAgent                           # noqa: E402

NAS = "/mnt/idlab-nas/users/charles/robo-arm-fbcpr"
EVAL_TASKS = ["reach", "lift_center", "lift_left", "lift_right", "lift_far_left", "lift_far_right"]
# the two trainers spell the far slots differently (AGENTS.md "Cube positions"): fb_train.py uses
# lift_far_left, the expert files are named expert_lift_farleft.
EXPERT_STEM = {"lift_far_left": "lift_farleft", "lift_far_right": "lift_farright"}


# --------------------------------------------------------------------------- agent loading
def load_agent(ckpt: str, device: str) -> tuple[Any, str]:
    """FBAgent.load / FBcprAgent.load (metamotivo/fb/agent.py:313 reads config.json and rebuilds the
    agent), chosen by the presence of ``archi.discriminator`` in the saved config -- only FBcprAgentConfig
    has a discriminator/critic."""
    ckpt_dir = Path(ckpt)
    if not (ckpt_dir / "config.json").is_file() or not (ckpt_dir / "model" / "model.safetensors").is_file():
        raise FileNotFoundError(f"{ckpt_dir} is not a metamotivo checkpoint (needs config.json + model/model.safetensors)")
    with (ckpt_dir / "config.json").open() as f:
        try:
            cfg = json.load(f)
        except json.JSONDecodeError as exc:  # a truncated copy (the trainer rewrites these in place) is the usual cause
            raise ValueError(f"{ckpt_dir / 'config.json'} is not valid JSON: {exc}") from exc
    kind = "fbcpr" if "discriminator" in cfg["model"]["archi"] else "fb"
    cls = FBcprAgent if kind == "fbcpr" else FBAgent
    if device.startswith("cpu"):
        # metamotivo/fb/agent.py:322 calls torch.load(...) with no map_location and optimizers.pth holds CUDA
        # storages, so a cpu device raises RuntimeError. Shim it — only used for GPU-free probing.
        orig_load = torch.load

        def _cpu_load(*a: Any, **kw: Any) -> Any:
            kw.setdefault("map_location", "cpu")
            return orig_load(*a, **kw)

        torch.load = _cpu_load  # pyright: ignore[reportGeneralTypeIssues]
        try:
            agent = cls.load(str(ckpt), device=device)
        finally:
            torch.load = orig_load  # pyright: ignore[reportGeneralTypeIssues]
    else:
        agent = cls.load(str(ckpt), device=device)
    agent._model.eval()
    return agent, kind


# --------------------------------------------------------------------------- expert references
@dataclass
class ExpertEpisode:
    """one cached successful expert episode. Row convention (temp/fb_cpr_train.py:179-190): frame 0 is the
    state ``reset()`` produced, ``actions[t]`` is the action LEADING to ``observations[t+1]`` (the FB-correct
    convention, unlike the SB3 chunk files), and the last row of each episode is padded (action 0, reward 0,
    terminated True), so an episode of length L has L-1 real transitions. ``physics[t]`` is the (qpos,qvel)
    of that same frame **for reach** but not exactly for lift — see :func:`restore_episode_start`."""
    obs: np.ndarray          # (L, 65) float32 -- the env's own fb_obs
    physics: np.ndarray      # (L, 38) qpos || qvel
    actions: np.ndarray      # (L, 7)
    focus_idx: int
    episode_id: int
    steps: int               # reference frames used by the search (<= L - 1)

    @property
    def ref_obs(self) -> np.ndarray:
        return self.obs[:self.steps]


def load_expert_episodes(path: str, n_refs: int, max_steps: int, which: str = "longest") -> list[ExpertEpisode]:
    d = np.load(path)
    obs, phys, acts = d["observations"], d["physics"], d["actions"]
    lens, focus, ep_ids = d["ep_lengths"], d["cube_focus_idxs"], d["episode_ids"]
    offs = np.concatenate([[0], np.cumsum(lens)])
    eps = []
    for k in range(len(lens)):
        a, b = int(offs[k]), int(offs[k + 1])
        eps.append(ExpertEpisode(obs=obs[a:b], physics=phys[a:b], actions=acts[a:b],
                                 focus_idx=int(focus[a]), episode_id=int(ep_ids[a]),
                                 steps=min(b - a - 1, max_steps)))
    eps = [e for e in eps if e.steps >= 8]
    if not eps:
        raise ValueError(f"{path}: no expert episode with >= 8 usable steps")
    # "longest" keeps the episodes that use the most of the horizon: they contain the whole reach+grasp+
    # lift, while a truncated success only shows the reach. "first" keeps file order.
    if which == "longest":
        eps.sort(key=lambda e: -e.steps)
    elif which != "first":
        raise ValueError(f"unknown which={which!r}: expected 'longest' or 'first'")
    return eps[:n_refs]


# --------------------------------------------------------------------------- env state restore
def _apply_episode_meta(env: Any, ep: ExpertEpisode) -> None:
    """The per-episode internals that ``reset()`` would have set, applied after any start-state change:
    step counter, curriculum flags, and which cube is the target. The lift/reach GOAL cannot be recovered
    from the expert file (it is not stored and not part of the 65-dim fb_obs, src/environment.py:169-172),
    so it is re-sampled the way reset() does; the align cost never sees it, and the dense-reward evaluation
    uses ordinary seeded resets instead."""
    env.timesteps = 0
    env.episode_id = ep.episode_id
    if ep.focus_idx >= 0:                               # only the lift env uses a focus (reset, :642-649)
        env.cube_focus_idx = ep.focus_idx
        env.target_cube_id = env.cube_a_id if ep.focus_idx == 0 else env.cube_b_id
    env.z_height_achieved = False
    env.object_start_height = float(env.base_pos_world[2]) + 0.01          # as in reset()
    env._sample_target()                                                   # lift: above the current target cube


def _start_from_physics(env: Any, ep: ExpertEpisode) -> np.ndarray:
    """Write the episode's frame-0 (qpos, qvel) back into MuJoCo (``set_physics_state``,
    src/environment.py:263) and set the mink/mocap bookkeeping the way reset() leaves it."""
    env.set_physics_state(ep.physics[0].astype(np.float64))
    env.data.ctrl[:6] = ep.physics[0][:6].astype(np.float64)   # position actuators: ctrl == qpos at that frame
    env.configuration.update(env.data.qpos)
    env.posture_task.set_target_from_configuration(env.configuration)
    import mink
    mink.move_mocap_to_frame(env.model, env.data, "target", "gripperframe", "site")
    _apply_episode_meta(env, ep)
    return np.asarray(env._get_obs_info()[0], dtype=np.float64)


def _start_from_reset(env: Any, ep: ExpertEpisode, seed: int) -> np.ndarray:
    """Reproduce the expert's start by resetting the same way the collector did (same ctor args, so a forced
    cube position makes the layout deterministic) instead of writing the physics columns."""
    env.reset(seed=seed)
    _apply_episode_meta(env, ep)
    return np.asarray(env._get_obs_info()[0], dtype=np.float64)


def restore_episode_start(env: Any, ep: ExpertEpisode, mode: str = "physics", seed: int = 0) -> np.ndarray:
    """Put ``env`` into the state the expert episode started in and return its observation.

    Two ways to get there, and they are NOT equivalent (measured on $NAS/data/expert, `--selftest`):
    ``physics`` is exact for reach (frame-0 max |obs diff| 8.7e-08, 59-step replay 8e-07) but off by
    3.6e-02 for lift — the mismatch sits entirely in the velocity-derived block fb_obs[21:27] =
    ``data.cvel[gripper_body_id]``, i.e. the stored physics row and the stored observation row of a lift
    episode were not captured at the same simulation instant (the arm is still swinging after reset's 10
    settle steps: ``data.qvel[2]`` = -1.91 rad/s). ``reset`` is exact for the forced-position lift episodes
    (1.0e-07 over 59 steps) but wrong for reach, which randomises the cube slots at reset. Pick per
    episode with :func:`select_start_mode`.
    """
    env.reset(seed=seed)                                     # clears mj data + last_action_smoothed
    if mode == "physics":
        return _start_from_physics(env, ep)
    if mode == "reset":
        return _start_from_reset(env, ep, seed)
    raise ValueError(f"unknown start mode {mode!r} (physics|reset)")


START_TOL = 1e-3


def select_start_mode(env: Any, ep: ExpertEpisode, seed: int = 0, reset_seeds: int = 6) -> tuple[str, int, float]:
    """Return the (mode, seed, frame-0 residual) whose start state reproduces the stored ``observations[0]``
    most closely. Self-validating: the file tells us which of the two routes is consistent for this task."""
    best = ("physics", seed, float(np.abs(restore_episode_start(env, ep, "physics", seed) - ep.obs[0]).max()))
    if best[2] < START_TOL:
        return best
    for s in range(seed, seed + max(1, reset_seeds)):
        resid = float(np.abs(restore_episode_start(env, ep, "reset", s) - ep.obs[0]).max())
        if resid < best[2]:
            best = ("reset", s, resid)
        if resid < START_TOL:
            break
    return best


def replay_reference(env: Any, ep: ExpertEpisode, mode: str = "physics", seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Replay the episode's STORED actions from the chosen start state; returns (replayed obs, stored
    obs) for the compared frames. ``--selftest`` uses this to measure restore fidelity."""
    obs = restore_episode_start(env, ep, mode, seed)
    seq = [obs]
    for t in range(1, ep.steps):
        obs, _r, term, trunc, _i = env.step(ep.actions[t - 1])
        seq.append(np.asarray(obs, dtype=np.float64))
        if term or trunc:
            break
    got = np.stack(seq)
    return got, ep.ref_obs[:len(got)]


# --------------------------------------------------------------------------- the search problem
@dataclass
class Score:
    """what vendor/crossembodiment/search.py:SearchLoop wants from the scorer: an object with .cost."""
    cost: np.ndarray
    align: np.ndarray = field(default_factory=lambda: np.zeros(0))
    task_cost: np.ndarray = field(default_factory=lambda: np.zeros(0))
    hold_cost: np.ndarray = field(default_factory=lambda: np.zeros(0))
    hold_soft: np.ndarray = field(default_factory=lambda: np.zeros(0))
    hold_strict: np.ndarray = field(default_factory=lambda: np.zeros(0))


# the per-step dense-reward maxima src/fb_train.py divides the training targets by (measured 7.498 lift, 2.487
# reach). Used only to put the return cost on a 0..1 scale so the two cost columns are comparable.
REWARD_SCALE = {"lift": 8.0, "reach": 2.5}

# Success is what the task actually asks for, but it is a THRESHOLD predicate: lift needs the cube more than 5 cm
# above its start height AND within 5 cm (xyz) of `dynamic_goal_pos` (audit C5 success v2; the pre-C5 test was
# |cube_z - goal_z| < 5 cm, z-only/xy-blind), reach needs the
# gripper site within 5 cm of `dynamic_goal_pos` (src/environment.py:810-811). A search cannot use the raw
# threshold: across rounds 1-4 success was constant at 0 in 32 of the 46 cells that had >= 4 latents to compare.
# The first version of this cost used a 4 cm ramp around each lift threshold and produced an EXACTLY FLAT cost -
# measured with temp/probe_hold.py on ckpt_v3/{fbcpr_best,fb_best}/lift_left: over 150 steps from the cost seeds a
# fixed z moves the cube at most 0.036 m and the min |cube z - goal z| stays 0.17-0.21 m, so every candidate scored
# hold_cost 1.0000 (the search printed "start 1.0000 -> best 0.9987", i.e. noise). The bands below are therefore
# task-specific and measured: for lift the ramps are wide enough that partial progress separates (random z 0.006,
# goal z 0.014-0.192 on the two checkpoints), while reach roll-outs already come within 3-15 cm of the goal, so
# there the tight predicate-anchored ramp is the discriminative one (0.000 vs 1.000 per seed). ES/LSO use RANK
# fitness, so only the ordering matters, not the absolute scale.
# Unlike the dense reward this is not farmable by dragging the cube along the table: both lift ramps are measured
# against THIS episode's own goal height, and horizontal motion raises neither.
HOLD_LIFT_BAND = 0.10    # lift credit saturates 10 cm above the cube's start height
HOLD_GOAL_BAND = 0.30    # goal credit ramps over 30 cm of xyz distance ||cube - goal|| (audit C5; was |dz| only)
HOLD_REACH_RAMP = 0.04   # reach ramp width, centred on the env's own 5 cm predicate
HOLD_REACH_AT = 0.07     # reach: 0 at 7 cm from the goal, 1 at 3 cm
# The soft ramp above carries the gradient (a wide band is the only thing that separates candidates at
# initialisation), but on its own it buys dense reward without buying the metric: searching it on
# ckpt_v3/fbcpr_best/lift_left took the cost 0.928 -> 0.565 and the searched latent scored 692.8 +- 247.1 eval
# reward against reward_inference's 375.9, yet its success stayed 0.00. So the searched cost is the weighted sum
# below: the strict term is the env's predicate itself, and a latent that satisfies it cannot be beaten by one that
# only imitates the shape of a lift. HOLD_STRICT_WEIGHT is a plain trade-off knob, not a tuned value.
HOLD_STRICT_WEIGHT = 0.5


def hold_signal(env: Any, strict: bool = False) -> float:
    """How close this timestep is to the env's own success predicate, 0..1. Reads the live sim state, the same
    quantities `_compute_reward` uses. `strict=True` returns the predicate itself (1.0 / 0.0), i.e. exactly what
    `temp/success_probe.py` and the training runs' eval count as a successful step.

    Audit C5: lift strict is now success v2 — `dz > 0.05 AND ||cube - goal||_xyz < 0.05` — and the soft
    "near" ramp is on xyz distance to the goal (same 0.30 m band), not on goal height alone. A cube at
    goal height but +0.25 m in x now scores strict 0.0 / soft ~0.17, not 1.0 / 1.0."""
    if isinstance(env, SO101LiftEnv):
        start_h = env.object_start_height
        if start_h is None:                      # SO101LiftEnv.__init__ sets it to None; reset() assigns it
            raise RuntimeError("hold_signal called before reset(): object_start_height is unset")
        cube_pos = np.asarray(env.data.xpos[env.target_cube_id], dtype=np.float64)
        dz = float(cube_pos[2] - float(start_h))
        goal_dist = float(np.linalg.norm(cube_pos - np.asarray(env.dynamic_goal_pos, dtype=np.float64)))
        if strict:
            return 1.0 if (dz > 0.05 and goal_dist < 0.05) else 0.0
        lifted = float(np.clip(dz / HOLD_LIFT_BAND, 0.0, 1.0))
        near = float(np.clip((HOLD_GOAL_BAND - goal_dist) / HOLD_GOAL_BAND, 0.0, 1.0))
        return lifted * near
    d = float(np.linalg.norm(env.data.site_xpos[env.gripper_site_id] - env.dynamic_goal_pos))
    if strict:
        return 1.0 if d < 0.05 else 0.0                                # src/environment.py:810-811
    return float(np.clip((HOLD_REACH_AT - d) / HOLD_REACH_RAMP, 0.0, 1.0))





class AlignProblem:
    """Scores a candidate latent two ways; `--objective` picks which one the search optimises.

    align      1 - mean_t cos(B(s_t), B(g_t)), averaged over reference episodes, each rolled from that reference's
               own start state. This is the crossembodiment BFM-align objective (vendor/model/bfm_align.py).
    reward     1 - sum_t r_t / (reward_scale * effective_steps): the env's dense reward, rolled from
               ordinary resets (--cost-seeds) and averaged (effective_steps = min(--rollout-steps, the env
               horizon), audit R6). Reference-free — it measures the task, not one cached
               episode, and it is the same quantity the eval protocol reports.
    hold       1 - mean_t hold_signal(t): a softened version of the env's OWN success predicate (see hold_signal),
               measured from the same ordinary resets. Chosen because dense reward and success are effectively
               decoupled here (Pearson -0.07 over the 2051 scored rows of rounds 1-4, and every reward cell above
               750 has success 0.00), so a return-maximising z is not a success-maximising z.
    both       score all of them, optimise align (legacy; audit C6 requires --allow-align-objective).
               Every reported latent carries every column in every mode; align is diagnostic-first.

    One env instance per (candidate, reference) for align, and one distinct env per candidate in each
    lockstep cost batch (reused across cost seeds, since batches run sequentially and reset every env) —
    envs are stateful MuJoCo wrappers, so two candidates in one lockstep batch must never share an env
    object (audit R1)."""

    def __init__(self, agent: Any, refs: list[ExpertEpisode], envs: list[Any], device: str,
                 start_from: str = "auto", seed: int = 0, reset_seeds: int = 6,
                 objective: str = "reward", cost_seeds: tuple[int, ...] = (11, 12, 13, 14),
                 rollout_steps: int = 200, reward_scale: float = 8.0):
        self.model = agent._model
        self.device = device
        self.refs = refs
        self.envs = envs
        self.Bg = [embed(self.model, e.ref_obs, device) for e in refs]   # (steps, z_dim) per reference
        # which start-state route reproduces each reference's stored observations[0]
        self.starts: list[tuple[str, int, float]] = [
            select_start_mode(envs[0], e, seed, reset_seeds) if start_from == "auto"
            else (start_from, seed, float(np.abs(restore_episode_start(envs[0], e, start_from, seed)
                                                - e.obs[0]).max()))
            for e in refs]
        self.start_report = [{"mode": m, "seed": s, "frame0_max_diff": d} for m, s, d in self.starts]
        print("   start state: " + ", ".join(f"ep{i} {m}/seed{s} resid {d:.2e}" for i, (m, s, d) in enumerate(self.starts)),
              flush=True)
        self.objective = objective
        self.cost_seeds = tuple(cost_seeds)
        self.rollout_steps = int(rollout_steps)
        # Audit R6: reach episodes truncate at 100 steps, so dividing a 200-step rollout's return by
        # 200 would floor every cost at ~0.5. Roll/divide by the episode horizon actually reachable.
        self.effective_steps = min(self.rollout_steps, int(envs[0].max_episode_steps))
        self.reward_scale = float(reward_scale)
        # the optimiser only ever needs the column it is optimising; the others are scored for the report rows
        self.want_align = objective not in ("reward", "hold")
        self.want_return = objective not in ("align", "hold")
        self.want_hold = objective in ("hold", "both")
        if objective == "hold":
            print(f"   cost: hold predicate over {self.effective_steps} steps from resets {list(self.cost_seeds)} "
                  f"(lift band {HOLD_LIFT_BAND} m x goal band {HOLD_GOAL_BAND} m; reach ramp "
                  f"{HOLD_REACH_RAMP} m at {HOLD_REACH_AT} m)", flush=True)
        elif objective != "align":
            print(f"   cost: return over {self.effective_steps} steps from resets {list(self.cost_seeds)}, "
                  f"scale {self.reward_scale}/step", flush=True)

    def rollout_obs(self, env: Any, ep: ExpertEpisode, z_row: np.ndarray, idx: int) -> np.ndarray:
        mode, seed, _resid = self.starts[idx]
        obs = restore_episode_start(env, ep, mode, seed)
        z = torch.as_tensor(z_row.reshape(1, -1), dtype=torch.float32, device=self.device)
        seq = [obs]
        for _ in range(1, ep.steps):
            o = torch.as_tensor(obs, dtype=torch.float32, device=self.device).reshape(1, -1)
            with torch.no_grad():
                action = self.model.act(o, z, mean=True).cpu().numpy()[0]
            obs, _r, term, trunc, _i = env.step(action)
            seq.append(np.asarray(obs, dtype=np.float64))
            if term or trunc:
                break
        return np.stack(seq)

    def rollout_return(self, env: Any, z_row: np.ndarray, seed: int) -> float:
        """roll the fixed latent for ``rollout_steps`` steps from an ordinary reset (the eval protocol's start
        distribution, not the expert's) and return the undiscounted episode return."""
        obs, _info = env.reset(seed=seed)
        z = torch.as_tensor(np.asarray(z_row).reshape(1, -1), dtype=torch.float32, device=self.device)
        total = 0.0
        for _ in range(self.rollout_steps):
            o = torch.as_tensor(obs, dtype=torch.float32, device=self.device).reshape(1, -1)
            with torch.no_grad():
                action = self.model.act(o, z, mean=True).cpu().numpy()[0]
            obs, r, term, trunc, _i = env.step(action)
            total += float(r)
            if term or trunc:
                break
        return total

    def return_cost(self, Z: np.ndarray) -> np.ndarray:
        """cost[i] = 1 - return / (reward_scale * effective_steps), averaged over the --cost-seeds starts. Lower is
        better and 0 is the dense-reward ceiling, so the column reads on the same scale as the align column.

        All candidates for one start are rolled in lockstep with ONE actor call per timestep (``model.act`` takes a
        batch of obs and a batch of z, as so101_seq_search.py already does). Per-candidate stepping costs one GPU
        call per (candidate, seed, step): measured ~20 env steps/s that way, which puts a 20-generation search at
        ~9 min per task instead of ~2.5."""
        n = len(Z)
        out = np.empty((n, len(self.cost_seeds)), dtype=np.float64)
        zt = torch.as_tensor(np.asarray(Z, dtype=np.float64), dtype=torch.float32, device=self.device)
        for k, sd in enumerate(self.cost_seeds):
            # Audit R1: seed batches run sequentially and every env is reset at batch start, so reuse
            # the same first n (distinct) envs for every seed. The old modulo stride aliased env objects
            # between candidates whenever refs < 4, corrupting both candidates' lockstep trajectories.
            envs_k = self.envs[:n]
            assert len(envs_k) == n and len({id(e) for e in envs_k}) == len(envs_k), \
                "return_cost: lockstep candidates must each own a distinct env object (audit R1)"
            obs = [np.asarray(env.reset(seed=sd)[0], dtype=np.float32) for env in envs_k]
            total = np.zeros(n, dtype=np.float64)
            alive = np.ones(n, dtype=bool)
            for _ in range(self.effective_steps):
                if not alive.any():
                    break
                with torch.no_grad():
                    o = torch.as_tensor(np.stack(obs), dtype=torch.float32, device=self.device)
                    acts = self.model.act(o, zt, mean=True).cpu().numpy()
                for i, env in enumerate(envs_k):
                    if not alive[i]:
                        continue
                    nxt, r, term, trunc, _i = env.step(acts[i])
                    obs[i] = np.asarray(nxt, dtype=np.float32)
                    total[i] += float(r)
                    if term or trunc:
                        alive[i] = False
            out[:, k] = 1.0 - total / (self.reward_scale * self.effective_steps)
        return out.mean(axis=1)

    def hold_cost(self, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(cost, soft, strict) per candidate. soft = mean_t hold_signal(t) over the full `effective_steps` horizon,
        averaged over the --cost-seeds ordinary resets; strict = mean_t of the env's own predicate; cost =
        1 - ((1 - HOLD_STRICT_WEIGHT) * soft + HOLD_STRICT_WEIGHT * strict), which is what the search optimises.

        The mean runs over the full horizon, so steps after an early termination count as 0: dropping the cube
        (which ends the episode) is charged for the rest of the horizon instead of being forgiven by ending early.
        Same lockstep batching as `return_cost`."""
        n = len(Z)
        soft = np.empty((n, len(self.cost_seeds)), dtype=np.float64)
        strict = np.empty((n, len(self.cost_seeds)), dtype=np.float64)
        zt = torch.as_tensor(np.asarray(Z, dtype=np.float64), dtype=torch.float32, device=self.device)
        for k, sd in enumerate(self.cost_seeds):
            # Audit R1: same distinct-env reuse as return_cost (see there).
            envs_k = self.envs[:n]
            assert len(envs_k) == n and len({id(e) for e in envs_k}) == len(envs_k), \
                "hold_cost: lockstep candidates must each own a distinct env object (audit R1)"
            obs = [np.asarray(env.reset(seed=sd)[0], dtype=np.float32) for env in envs_k]
            acc = np.zeros(n, dtype=np.float64)
            acc_s = np.zeros(n, dtype=np.float64)
            alive = np.ones(n, dtype=bool)
            for _ in range(self.effective_steps):
                if not alive.any():
                    break
                with torch.no_grad():
                    o = torch.as_tensor(np.stack(obs), dtype=torch.float32, device=self.device)
                    acts = self.model.act(o, zt, mean=True).cpu().numpy()
                for i, env in enumerate(envs_k):
                    if not alive[i]:
                        continue
                    nxt, _r, term, trunc, _i = env.step(acts[i])
                    obs[i] = np.asarray(nxt, dtype=np.float32)
                    acc[i] += hold_signal(env)
                    acc_s[i] += hold_signal(env, strict=True)
                    if term or trunc:
                        alive[i] = False
            soft[:, k] = acc / self.effective_steps
            strict[:, k] = acc_s / self.effective_steps
        smean, tmean = soft.mean(axis=1), strict.mean(axis=1)
        cost = 1.0 - ((1.0 - HOLD_STRICT_WEIGHT) * smean + HOLD_STRICT_WEIGHT * tmean)
        return cost, smean, tmean

    def align_cost(self, Z: np.ndarray) -> np.ndarray:
        """align[i] = candidate i's align cost averaged over all references.

        The average is load-bearing, not cosmetic. Scoring candidates round robin over the references instead
        (one rollout per candidate) silently ranks them against *different* targets: measured on reach, the same
        z cost 0.4435 on ep0 and 0.6947 on ep1, so a search that happened to sample its winner on the easier
        reference reported 0.058 for a latent that scored 0.197 when re-measured on the other one."""
        parts = np.empty((len(Z), len(self.refs)), dtype=np.float64)
        for i, z_row in enumerate(Z):
            for j, ep in enumerate(self.refs):
                env = self.envs[(i * len(self.refs) + j) % len(self.envs)]
                got = self.rollout_obs(env, ep, z_row, j)
                # Audit R5: score only post-step frames (got[1:] vs Bg[j][1:], no frame-0 dilution) with a
                # fixed denominator of ep.steps - 1, so frames after an early termination stay 0 instead of
                # being forgiven by a shorter prefix mean.
                cos = cos_per_frame(embed(self.model, got[1:], self.device), self.Bg[j][1:])
                full = np.zeros(ep.steps - 1)          # post-step frames: 1 .. steps-1
                full[:len(cos)] = cos                  # frames after early termination stay 0
                parts[i, j] = 1.0 - full.mean()
        return parts.mean(axis=1)

    def score(self, Z: np.ndarray, want_align: bool | None = None, want_return: bool | None = None,
              want_hold: bool | None = None) -> Score:
        """.cost is the column the search optimises; the others are kept so every mode reports all of them."""
        al = self.align_cost(Z) if (want_align if want_align is not None else self.want_align) else np.zeros(0)
        tk = self.return_cost(Z) if (want_return if want_return is not None else self.want_return) else np.zeros(0)
        hk = hs = np.zeros(0)
        if want_hold if want_hold is not None else self.want_hold:
            hk, hs, ht = self.hold_cost(Z)
        else:
            ht = np.zeros(0)
        cost = tk if self.objective == "reward" else hk if self.objective == "hold" else al
        return Score(cost, al, tk, hk, hs, ht)


# --------------------------------------------------------------------------- baselines
class RewardSearch:
    """The z the training runs actually use. ``reward_inference`` is bound to the UNBOUND
    src/fb_train.py:Workspace.reward_inference, so this is the same code path (buffer sample ->
    env._compute_fb_reward -> model.reward_inference), not a reimplementation."""

    def __init__(self, agent: Any, replay_buffer: dict[str, Any], num_inference_samples: int,
                 seed: int = 0) -> None:
        self.agent = agent
        self.replay_buffer = replay_buffer
        # `seed` is what Workspace.reward_inference now uses for its local inference generator
        # (audit C2); kept here so --seed in this driver actually controls the baseline draw.
        self.cfg = SimpleNamespace(num_inference_samples=num_inference_samples, seed=seed)

    reward_inference = fb_train.Workspace.reward_inference  # pyright: ignore[reportAssignmentType]


def build_train_buffer(agent: Any, dataset_root: str) -> dict[str, Any]:
    """the same buffer Workspace.init_replay_buffer (src/fb_train.py:332) builds for training."""
    t0 = time.time()
    data = fb_train.load_data(dataset_root)
    if data is None:
        raise ValueError(f"no parsed FB dataset under {dataset_root}")
    buf = {"train": DictBuffer(capacity=data["observation"].shape[0], device=agent.device)}
    buf["train"].extend(data)
    del data
    print(f"   buffer ready with {len(buf['train'])} transitions in {time.time() - t0:.1f} s", flush=True)
    return buf


def baseline_zs(agent: Any, model: Any, refs: list[ExpertEpisode], device: str,
                reward_search: RewardSearch | None, task_parts: list[str], env: Any,
                seed: int = 0) -> dict[str, np.ndarray]:
    """the z's to compare. Keys become the report's rows.

    goal      model.goal_inference on the LAST reference frame (what the expert ended at)
    trajmean  project_z(mean_t B(g_t)) -- for FB-CPR this is exactly encode_expert's aggregation
              (metamotivo/fb_cpr/agent.py:121-130: sequence-mean of B, then project_z)
    reward    RewardSearch: the current method (src/fb_train.py:485)
    random    a point on the latent sphere, the control
    """
    out: dict[str, np.ndarray] = {}
    last = embed(model, np.stack([e.ref_obs[-1] for e in refs]), device)
    out["goal"] = project_z(last.mean(0))
    all_b = np.concatenate([embed(model, e.ref_obs, device) for e in refs], axis=0)
    out["trajmean"] = project_z(all_b.mean(0))
    if reward_search is not None:
        # Pin the torch RNG before the Monte-Carlo estimate. DictBuffer.sample() draws from the **global**
        # torch RNG (metamotivo/buffers/buffers.py:92-93 `torch.randint`) and nothing else in the pipeline
        # seeds it, so without this the reward-inference z depends on how much randomness the process
        # consumed beforehand. Measured on identical weights and identical eval episodes (rounds 3 vs 4):
        # align shifted by 0.016-0.057 and per-cell eval reward by up to +-250 (mean |delta| 14-79), which is
        # the same size as the method deltas being compared here.
        torch.manual_seed(seed)
        # Called after a SEEDED reset (audit C3: this used to be an unseeded reset, so the Track-F
        # baseline encoded one random reach goal). This `reward` z is still a SINGLE fixed z:
        # Track F. The production-comparable per-episode baseline is Track P in run_task below.
        env.reset(seed=seed)
        out["reward"] = reward_search.reward_inference(task_parts, env).detach().cpu().numpy().reshape(-1)
    out["random"] = project_z(np.random.default_rng(0).standard_normal(model.cfg.archi.z_dim))
    return out


# --------------------------------------------------------------------------- env evaluation
def eval_z(env: Any, model: Any, z: np.ndarray | None, n_eps: int, seed0: int, is_lift: bool,
           z_provider: Any = None) -> dict[str, Any]:
    """Ordinary seeded episodes, scored like src/fb_train.py:eval (dense reward, mean/std) plus the
    success predicates (audit C5 v2 for lift: cube lifted above its start AND xyz-within 5 cm of the
    goal; reach: end effector within 5 cm of the goal at some point).

    Track F (default): the fixed `z` is used for every episode. Track P: pass `z_provider(env)`,
    called after each episode's reset to re-infer z for that episode's goal (production protocol);
    `z` is then ignored and may be None. Reach Track-F rows are a fixed-z compromise over many
    goals and are NOT production-comparable (audit C3) — label them as such wherever reported."""
    dev = str(next(model.parameters()).device)
    zt = torch.as_tensor(z.reshape(1, -1), dtype=torch.float32, device=dev) if z is not None else None
    rewards, succ, min_dist = [], [], []
    for ep in range(n_eps):
        obs, _info = env.reset(seed=seed0 + ep)
        if z_provider is not None:
            zt = torch.as_tensor(
                np.asarray(z_provider(env)).reshape(1, -1), dtype=torch.float32, device=dev
            )
        total, dist = 0.0, float("inf")
        lifted = False
        done = False
        while not done:
            o = torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=zt.device).reshape(1, -1)
            with torch.no_grad():
                action = model.act(o, zt, mean=True).cpu().numpy()[0]
            obs, r, term, trunc, _i = env.step(action)
            total += float(r)
            if is_lift:
                cube = env.data.xpos[env.target_cube_id]
                lifted |= bool((cube[2] - env.object_start_height > 0.05)
                               and float(np.linalg.norm(cube - env.dynamic_goal_pos)) < 0.05)
                dist = min(dist, float(np.linalg.norm(cube - env.dynamic_goal_pos)))
            else:
                dist = min(dist, float(np.linalg.norm(env.data.site_xpos[env.gripper_site_id] - env.dynamic_goal_pos)))
            done = bool(term or trunc)
        rewards.append(total)
        succ.append(1.0 if (lifted if is_lift else dist < 0.05) else 0.0)
        min_dist.append(dist)
    return {"reward_mean": float(np.mean(rewards)), "reward_std": float(np.std(rewards)),
            "success_rate": float(np.mean(succ)), "min_goal_dist_mean": float(np.mean(min_dist)),
            "rewards": [round(x, 3) for x in rewards]}


# --------------------------------------------------------------------------- driver
def make_eval_env(task: str, focus_idx: int = 0) -> Any:
    """exactly the kwargs Workspace.eval (src/fb_train.py:412-432) uses, so the eval numbers land on the
    same scale as the wandb curves. ``focus_idx`` is pinned to 0 for evaluation (as the training runs do) but
    must be the reference episode's own ``cube_focus_idx`` for a search rollout: with
    ``forced_cube_pos_idx`` the forced slot is given to the **target** cube, so focus 0/1 mirror the layout
    (measured: focus 0 → cube A at rel (0.20, 0.00) and cube B at one of 4 drawn slots; focus 1 → swapped)."""
    parts = task.split("_")
    if "reach" in parts[0]:
        return SO101ReachEnv(render_mode=None, reward_type="dense", control_mode="delta_end_effector",
                             fb_train=True, evaluate=True)
    return SO101LiftEnv(render_mode=None, reward_type="dense", control_mode="delta_end_effector",
                        fb_train=True, evaluate=True, forced_cube_pos_idx=fb_train.resolve_target_pos_idx(parts),
                        forced_cube_focus_idx=focus_idx)


def run_task(args, agent, kind: str, task: str, reward_search: RewardSearch | None, out_root: Path) -> dict[str, Any]:
    t0 = time.time()
    rec = RunRecorder(out_root / f"{task}")
    print(f"\n=== {task} ({kind}) -> {rec.out}", flush=True)
    expert_path = os.path.join(args.expert_dir, f"expert_{EXPERT_STEM.get(task, task)}.npz")
    refs = load_expert_episodes(expert_path, args.ref_episodes, args.ref_steps)
    print(f"   reference: {Path(expert_path).name} x {len(refs)} episodes, steps "
          f"{[e.steps for e in refs]}, focus {[e.focus_idx for e in refs]}", flush=True)

    # one MuJoCo instance per slot; a slot serves reference (i % len(refs)) round robin, and its env has to
    # be built with that reference's cube focus or the start state cannot be reproduced.
    # one env per (candidate, reference): AlignProblem.score rolls every candidate on every reference
    envs = [make_eval_env(task, refs[i % len(refs)].focus_idx) for i in range(args.slots * len(refs))]
    proto_env = make_eval_env(task)                     # focus 0, the Workspace.eval protocol, for the baselines
    is_lift = "lift" in task.split("_")[0]
    cost_seeds = tuple(int(s) for s in str(args.cost_seeds).split(",") if s.strip())
    problem = AlignProblem(agent, refs, envs, args.device, args.start_from, args.seed, args.reset_seeds,
                           objective=args.objective, cost_seeds=cost_seeds, rollout_steps=args.rollout_steps,
                           reward_scale=REWARD_SCALE["lift" if is_lift else "reach"])
    eval_env = proto_env

    # Audit C6: one pre-declared primary metric per run (hold objective -> success, else reward);
    # align is a diagnostic column, never the adoption criterion (see the acceptance gate below).
    primary_metric = "success_rate" if args.objective == "hold" else "reward_mean"
    report: dict[str, Any] = {"task": task, "kind": kind, "ckpt": str(args.ckpt),
                              "expert": expert_path, "ref_steps": [e.steps for e in refs],
                              "ref_episodes": len(refs), "start_state": problem.start_report,
                              "objective": args.objective, "primary_metric": primary_metric,
                              "align_role": "diagnostic only (audit C6)",
                              # Audit C3: the fixed-z rows below are Track F. For reach a fixed z is a
                              # compromise over many resampled goals and is NOT production-comparable;
                              # the production baseline is `eval_trackP_reward` (per-episode z).
                              "protocol": "Track F (fixed-z, seeded episodes)"
                                          + ("; reach rows: fixed-z compromise — not production-comparable"
                                             if not is_lift else ""),
                              "cost_seeds": list(cost_seeds),
                              "rollout_steps": args.rollout_steps,
                              # Audit R6: the denominator actually used (reachable horizon)
                              "effective_steps": problem.effective_steps}
    print(f"   primary metric: {primary_metric} | protocol: {report['protocol']}", flush=True)

    # ---- the baselines, scored on the same seeded episodes
    zs = baseline_zs(agent, agent._model, refs, args.device, reward_search, task.split("_"), eval_env,
                     seed=args.seed)
    print("   z radii: " + ", ".join(f"{k}={np.linalg.norm(v):.2f}" for k, v in zs.items()), flush=True)

    # ---- the search
    start_src = args.start
    if start_src == "goal":
        z0 = zs["goal"]
    elif start_src == "trajmean":
        z0 = zs["trajmean"]
    elif start_src == "reward":
        z0 = zs.get("reward", zs["goal"])
    elif start_src == "random":
        z0 = zs["random"]
    else:                                          # zero -> project_z of a tiny vector = arbitrary direction
        z0 = project_z(np.random.default_rng(args.seed).standard_normal(agent._model.cfg.archi.z_dim))
    Z0 = project_z(np.asarray(z0, dtype=np.float64).reshape(1, -1))
    start_score = problem.score(Z0)          # one candidate, cost already averaged over refs
    start_cost = float(start_score.cost[0])
    start_align = float(start_score.align[0]) if start_score.align.size else float("nan")
    report["start_cost"] = start_cost
    report["start_align_cost"] = start_align
    if args.objective in ("align", "both"):
        # Audit C6 step 3: align may only play a coarse role while the start latent is still far
        # (> ~0.15); below that it does not rank returns. The acceptance gate below still applies.
        print(f"   ⚠️ align objective (audit C6): start align {start_align:.4f} "
              f"({'coarse-improvement range' if start_align > 0.15 else 'SATURATED range <= 0.15 — align cannot select here; adoption requires held-out reward/success'})",
              flush=True)

    best: dict[str, Any] = {"cost": start_cost, "z": Z0[0].copy(), "gen": -1, "src": "start"}
    # the optimiser and SearchLoop take a **1-D** z: SearchLoop.step does copies(self.z, n) for the mean-z
    # rollout and ang_pair(z_prev, self.z) for the path length, and ES.tell keeps whatever shape it was handed
    # (vendor/crossembodiment/search.py:60-74, optim.py:143-145). Handing it (1, z_dim) makes ang_pair do
    # (1,100) @ (1,100) -> ValueError: matmul: ... size 1 is different from 100.
    opt = single_latent_optimizer(args.algo, Z0[0].copy(), sigma=args.sigma, lr=args.lr, pairs=args.pairs,
                                  seed=args.seed, sampling=args.sampling, fitness=args.fitness)
    n_cand = 2 * args.pairs
    if args.slots != n_cand:
        raise SystemExit(f"--slots is the candidate count and {args.algo} asks 2 * --pairs of them: "
                         f"got {args.slots} != {n_cand}")

    def record(sc: Score, i: int, z: np.ndarray, gen: int, src: str) -> dict[str, Any]:
        return {"cost": float(sc.cost[i]), "z": np.asarray(z).copy(), "gen": gen, "src": src}

    def row(loop: SearchLoop, gen: int, sc: Score) -> dict[str, Any]:
        return {"gen": gen, "cost_min": float(sc.cost.min()), "cost_mean": float(sc.cost.mean()),
                "cost_max": float(sc.cost.max()), "sigma": getattr(loop.opt, "step_sigma", ""),
                "best_cost": loop.best["cost"], "best_gen": loop.best["gen"], "best_src": loop.best["src"]}

    # n_slots only sizes the extra mean-z rollout (search.py:80 copies(self.z, n)); the score averages over
    # references itself, so one row is enough.
    loop = SearchLoop(opt, problem.score, record, n_slots=1, n_gens=args.gens, best=best,
                      eval_every=args.eval_every, row=row)
    if args.gens > 0:
        t_search = time.time()
        loop.run()
        report["search_seconds"] = round(time.time() - t_search, 1)
        print(f"   search: start {start_cost:.4f} -> best {loop.best['cost']:.4f} "
              f"(gen {loop.best['gen']}, {loop.best['src']}) in {report['search_seconds']:.0f} s", flush=True)
    zs["search"] = np.asarray(loop.best["z"], dtype=np.float64)
    zs["search_mean_z"] = np.asarray(loop.z.reshape(-1), dtype=np.float64)

    report["search"] = {"algo": args.algo, "start_from": start_src, "start_cost": start_cost,
                        "best_cost": loop.best["cost"], "best_gen": loop.best["gen"], "best_src": loop.best["src"],
                        "gens": args.gens, "slots": args.slots, "sigma": args.sigma, "lr": args.lr,
                        "pairs": args.pairs, "sampling": args.sampling, "fitness": args.fitness,
                        "seed": args.seed, "objective": args.objective, "cost_seeds": list(cost_seeds),
                        "rollout_steps": args.rollout_steps, "effective_steps": problem.effective_steps}

    # align cost of every candidate z, on the reference episodes themselves: the common yardstick
    probe = np.stack([project_z(np.asarray(zs[k], dtype=np.float64)) for k in zs])
    probe_score = problem.score(probe, want_align=True, want_return=True, want_hold=True)
    report["align_cost"] = {k: round(float(probe_score.align[i]), 5) for i, k in enumerate(zs)}
    report["task_cost"] = ({k: round(float(probe_score.task_cost[i]), 5) for i, k in enumerate(zs)}
                           if probe_score.task_cost.size else {})
    report["hold_cost"] = ({k: round(float(probe_score.hold_cost[i]), 5) for i, k in enumerate(zs)}
                           if probe_score.hold_cost.size else {})
    report["hold_soft"] = ({k: round(float(probe_score.hold_soft[i]), 5) for i, k in enumerate(zs)}
                           if probe_score.hold_soft.size else {})
    report["hold_strict"] = ({k: round(float(probe_score.hold_strict[i]), 5) for i, k in enumerate(zs)}
                             if probe_score.hold_strict.size else {})

    # env evaluation, identical seeded episodes for every z
    evals = {}
    for name, z in zs.items():
        if not args.eval_episodes:
            continue
        evals[name] = eval_z(make_eval_env(task), agent._model, project_z(np.asarray(z, dtype=np.float64)),
                             args.eval_episodes, args.eval_seed, is_lift)
        tc = report["task_cost"].get(name)
        hc = report["hold_cost"].get(name)
        hs = report["hold_strict"].get(name)
        print(f"   {name:12s} align {report['align_cost'][name]:.4f}"
              + (f" task {tc:.4f}" if tc is not None else "      ")
              + (f" hold {hc:.4f}/{hs:.4f}" if hc is not None and hs is not None else "      " * 2)
              + f"  reward {evals[name]['reward_mean']:8.2f} +- {evals[name]['reward_std']:6.2f}  "
              f"success {evals[name]['success_rate']*100:5.1f}%", flush=True)
    # Audit C3 Track P: the production baseline re-infers z per episode after that episode's reset.
    # Searched latents cannot enter Track P with a single fixed z, so this is reported separately
    # and never mixed into the Track-F rows above (headline reach numbers must use it).
    if reward_search is not None and args.eval_episodes:
        def _trackp_z(env: Any, _tp: list[str] = task.split("_")) -> np.ndarray:
            return reward_search.reward_inference(_tp, env).detach().cpu().numpy().reshape(-1)

        evals["reward_trackP"] = eval_z(make_eval_env(task), agent._model, None,
                                        args.eval_episodes, args.eval_seed, is_lift,
                                        z_provider=_trackp_z)
        report["eval_trackP_reward"] = evals["reward_trackP"]
        print(f"   reward_trackP (Track P, per-episode z) reward {evals['reward_trackP']['reward_mean']:8.2f} "
              f"+- {evals['reward_trackP']['reward_std']:6.2f}  "
              f"success {evals['reward_trackP']['success_rate']*100:5.1f}%", flush=True)
    # Audit C6 acceptance gate: the searched latent is adopted only if it beats its START latent on
    # held-out eval episodes (eval seeds, disjoint from the cost seeds) on the primary metric.
    # The start latent is always a candidate (search `best` is initialised with it), so a rejection
    # simply means "keep the start latent". An align-only winner that loses on both held-out
    # reward and success is therefore never adopted.
    gate: dict[str, Any] = {"primary_metric": primary_metric, "start_z": start_src,
                            "adopted": None, "note": "not evaluable (no eval episodes / start not evaluated)"}
    if args.eval_episodes and start_src in evals and "search" in evals:
        s_ev, b_ev = evals[start_src], evals["search"]
        if primary_metric == "success_rate":
            adopted = (b_ev["success_rate"], b_ev["reward_mean"]) > (s_ev["success_rate"], s_ev["reward_mean"])
        else:
            adopted = b_ev["reward_mean"] > s_ev["reward_mean"]
        gate = {"primary_metric": primary_metric, "start_z": start_src, "searched_z": "search",
                "start_primary": float(s_ev[primary_metric]), "search_primary": float(b_ev[primary_metric]),
                "start_reward_mean": float(s_ev["reward_mean"]), "search_reward_mean": float(b_ev["reward_mean"]),
                "start_success_rate": float(s_ev["success_rate"]), "search_success_rate": float(b_ev["success_rate"]),
                "adopted": bool(adopted),
                "note": ("adopt searched z" if adopted
                         else "REJECT searched z on held-out eval; keep the start latent"),
                "eval_seeds": f"{args.eval_seed}..{args.eval_seed + args.eval_episodes - 1} "
                              f"(disjoint from cost seeds {list(cost_seeds)})"}
        print(f"   acceptance gate ({primary_metric}): start {gate['start_primary']:.4g} vs "
              f"searched {gate['search_primary']:.4g} -> adopted={adopted}", flush=True)
    report["acceptance_gate"] = gate
    report["eval"] = evals
    report["seconds"] = round(time.time() - t0, 1)

    rec.best_z(loop.best["z"].reshape(1, -1))
    rec.z_trace(loop.trace_mean, loop.trace_best)
    rec.curve(loop.curve)
    rec.npz("search_best.npz", z=loop.best["z"], cost=np.array([loop.best["cost"]]),
            gen=np.array([loop.best["gen"]]),
            # Audit C6: consumers must check this before adopting the searched z downstream.
            adopted=np.array([1 if gate.get("adopted") else 0]),
            primary_metric=np.array([primary_metric]),
            z_all=np.stack([project_z(np.asarray(zs[k], dtype=np.float64)) for k in zs]),
            z_names=np.array(list(zs)))
    rows = []
    for k in zs:
        ev = evals.get(k)
        tail = [ev["reward_mean"], ev["reward_std"], ev["success_rate"], ev["min_goal_dist_mean"]] if ev else [""] * 4
        rows.append([k, report["align_cost"][k], report["task_cost"].get(k, ""), report["hold_cost"].get(k, ""),
                     report["hold_soft"].get(k, ""), report["hold_strict"].get(k, ""), *tail])
    if "reward_trackP" in evals:  # Track P row: cost columns are Track-F quantities, not applicable
        ev = evals["reward_trackP"]
        rows.append(["reward_trackP", "", "", "", "", "",
                     ev["reward_mean"], ev["reward_std"], ev["success_rate"], ev["min_goal_dist_mean"]])
    rec.eval_csv(["z", "align_cost", "task_cost", "hold_cost", "hold_soft", "hold_strict", "reward_mean",
                  "reward_std", "success_rate", "min_goal_dist"], rows)
    rec.summary(report)
    for e in envs[1:]:
        e.close()
    eval_env.close()
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="search the FB / FB-CPR latent z against cached expert trajectories "
                                            "and compare it with the reward_inference z")
    p.add_argument("--ckpt", required=True, help='checkpoint dir, e.g. .../fb_offline_ref/"best checkpoint"')
    p.add_argument("--tasks", nargs="+", default=EVAL_TASKS, choices=EVAL_TASKS)
    p.add_argument("--expert-dir", default=f"{NAS}/data/expert")
    p.add_argument("--dataset-root", default=f"{NAS}/data/fb",
                   help="the merged .npz tree the reward-inference baseline samples from (empty string = skip it)")
    p.add_argument("--num-inference-samples", type=int, default=50000, help="same as the training runs' eval")
    # search
    p.add_argument("--algo", default="es", choices=["es", "cem", "random", "cmaes"])
    p.add_argument("--pairs", type=int, default=8, help="candidates per generation = 2 * pairs")
    p.add_argument("--slots", type=int, default=16, help="env instances = candidates per generation")
    p.add_argument("--gens", type=int, default=40)
    p.add_argument("--sigma", type=float, default=0.25, help="fractional perturbation of z (single_z_search default)")
    p.add_argument("--lr", type=float, default=0.5, help="Adam lr on the sphere (single_z_search default)")
    p.add_argument("--sampling", default="independent", choices=["independent", "antithetic"])
    p.add_argument("--fitness", default="rank", choices=["rank", "raw"])
    p.add_argument("--start", default="goal", choices=["goal", "trajmean", "reward", "random"],
                   help="which inferred latent the optimiser starts from")
    p.add_argument("--start-from", default="auto", choices=["auto", "physics", "reset"],
                   help="how the expert episode's START STATE is reproduced: write its physics columns "
                        "(exact for reach) or re-reset the env (exact for forced-position lift); auto picks "
                        "whichever reproduces the stored observations[0]")
    p.add_argument("--reset-seeds", type=int, default=12, help="seeds probed when --start-from auto tries reset mode")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=10, help="also roll the mean latent every N generations")
    # references
    p.add_argument("--ref-episodes", type=int, default=2, help="expert episodes the slots are assigned to (round robin)")
    p.add_argument("--ref-steps", type=int, default=60, help="reference frames compared per episode (cost time ~ this)")
    # evaluation
    p.add_argument("--objective", default="reward", choices=["align", "reward", "hold", "both"],
                   help="what the search optimises (audit C6 default now 'reward'; align is diagnostic-only, needs --allow-align-objective): 'align' = 1 - mean cos(B(s_t), B(g_t)) against the cached "
                        "expert episodes (reference-anchored); 'reward' = 1 - return/(scale*steps) from "
                        "--cost-seeds resets (task-aware, reference-free); 'both' scores both and optimises align")
    p.add_argument("--cost-seeds", default="11,12,13,14",
                   help="reset seeds the 'reward' cost averages over; kept disjoint from --eval-seed so the "
                        "search never optimises the episodes it is later judged on")
    p.add_argument("--rollout-steps", type=int, default=200,
                   help="steps rolled per episode for the 'reward' cost (a full lift episode is 200, reach 100)")
    p.add_argument("--eval-episodes", type=int, default=10, help="0 disables the env evaluation")
    p.add_argument("--eval-seed", type=int, default=1000, help="identical for every z, so the comparison is paired")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default="../logs/latent_search")
    p.add_argument("--selftest", action="store_true",
                   help="only check that the restored state + stored actions reproduce the stored observations")
    p.add_argument("--allow-align-objective", action="store_true",
                   help="audit C6: explicitly allow an align-optimising run (coarse-improvement role "
                        "only, start align > ~0.15). Without this, --objective align|both is refused "
                        "before any checkpoint/data loading. Adoption still requires the held-out gate.")
    args = p.parse_args()
    # Audit R8: fail fast on the missing pycma dependency instead of crashing after the expensive
    # start-score computation inside single_latent_optimizer.
    if args.algo == "cmaes" and importlib.util.find_spec("cma") is None:
        p.error("--algo cmaes needs pycma (not installed)")
    if args.objective in ("align", "both") and not args.allow_align_objective:
        p.error("audit C6: --objective align|both is no longer a decision objective (align is "
                "goal-blind and saturated below ~0.05; paired R5 delta single-align -25.0 reward). "
                "Use --objective reward (primary=reward) or --objective hold (primary=success), "
                "or pass --allow-align-objective for a coarse-improvement diagnostic run.")

    run_name = f"{Path(args.ckpt).parent.name}__{Path(args.ckpt).name.replace(' ', '_')}"
    out_root = Path(args.out) / run_name
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"loading {args.ckpt}", flush=True)
    agent, kind = load_agent(args.ckpt, args.device)
    print(f"   {kind} agent: z_dim {agent._model.cfg.archi.z_dim}, seq_length "
          f"{agent._model.cfg.seq_length}, obs_dim {agent._model.cfg.obs_dim}, device {agent.device}", flush=True)

    if args.selftest:
        # the start-state helper is load-bearing: if (start state + stored actions) does not come back to
        # the stored observations, the search is aligning against the wrong trajectory.
        for task in args.tasks:
            expert_path = os.path.join(args.expert_dir, f"expert_{EXPERT_STEM.get(task, task)}.npz")
            for i, ep in enumerate(load_expert_episodes(expert_path, 3, args.ref_steps)):
                env = make_eval_env(task, ep.focus_idx)      # focus must match the reference (see make_eval_env)
                mode, seed, resid = select_start_mode(env, ep, args.seed, args.reset_seeds)
                got, want = replay_reference(env, ep, mode, seed)
                d = np.abs(got - want)
                print(f"   {task} ep{i} (len {ep.steps}, focus {ep.focus_idx}): start {mode}/seed {seed} "
                      f"frame0 {resid:.2e} -> replayed {len(got)} steps, max|obs diff| {d.max():.3e}, "
                      f"median {np.median(d):.3e}", flush=True)
                env.close()
        return

    reward_search = None
    if args.dataset_root:
        print("loading the offline dataset for the reward-inference baseline (this is the training runs' z)...",
              flush=True)
        reward_search = RewardSearch(agent, build_train_buffer(agent, args.dataset_root),
                                     args.num_inference_samples, seed=args.seed)

    all_reports = []
    for task in args.tasks:
        all_reports.append(run_task(args, agent, kind, task, reward_search, out_root))
    (out_root / "all.json").write_text(json.dumps(all_reports, indent=2))
    print(f"\nwrote {out_root}/all.json", flush=True)


if __name__ == "__main__":
    main()
