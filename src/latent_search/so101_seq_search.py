#!/usr/bin/env python
"""so101_seq_search.py — latent SEQUENCE search (one z per control step) on the SO-101 FB / FB-CPR checkpoints.

The counterpart to so101_latent_search.py, which searches a single z for a whole episode. This one copies
BFMTrack's LSO (Rupf et al. 2026) / BFM-Zero's trajectory adaptation from the vendored crossembodiment code:

    z_t^n = unit(mu_t + sigma * eps_t^n),  eps = pink noise along time (1/f^beta)
    r_t^n = cos(B(s_{t+1}^n), B(g_{t+1}))                      one reward per control step
    R_t^n = sum_{j>=t} gamma^(j-t) r_j^n                       each latent is credited only with what follows it
    A_t^n = R_t^n - mean_{i != n} R_t^i                        leave-one-out baseline
    mu_t  = unit(mu_t + Adam(mean_n A_t^n eps_t^n / sigma))

mu starts at the reference's own backward-map embeddings, unit-normalised — i.e. at Motivo's zero-shot
"embodiment-agnostic tracking" latent per step, so the search starts from something already plausible.

Run from src/:  python latent_search/so101_seq_search.py --ckpt ../logs/latent_search/ckpt_snapshot/fb_best
Cost, references, the restored episode start and the evaluation protocol are shared with the single-z adapter, so
the numbers in eval.csv are directly comparable with logs/latent_search/search_es/.
"""
# ruff: noqa: I001  (the sys.path shim sits inside the import block, same convention as temp/fb_cpr_train.py)
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

SRC = Path(__file__).resolve().parent.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from latent_search.so101_latent_search import (  # pyright: ignore[reportMissingImports]  # noqa: E402
    EXPERT_STEM,
    HOLD_STRICT_WEIGHT,
    ExpertEpisode,
    hold_signal,
    load_agent,
    load_expert_episodes,
    make_eval_env,
    restore_episode_start,
    select_start_mode,
)
from latent_search.vendor.crossembodiment.geometry import unit_sphere  # noqa: E402
from latent_search.vendor.crossembodiment.optim import LSO, TrajectoryAdaptation, colored_noise, with_mean  # noqa: E402
from latent_search.vendor.crossembodiment.records import RunRecorder  # noqa: E402
from latent_search.vendor.crossembodiment.search import SequenceSearchLoop  # noqa: E402
from latent_search.vendor.model.bfm_align import embed  # noqa: E402


class LSOGeneric(LSO):
    """The vendored LSO, but for any latent dimension.

    `vendor/crossembodiment/optim.py:263` hard-codes `colored_noise(beta, (n, 256, S))` because BFM-Track's
    latents are 256-dim; our FB checkpoints have z_dim 100, so the noise has to follow mu. Everything else
    (pink noise, antithetic pairs, returns-to-go, leave-one-out, Adam on the sphere) is inherited verbatim.
    """

    def ask(self) -> np.ndarray:
        S, d = self.mu.shape
        if self.antithetic:
            h = colored_noise(self.beta, (self.n // 2, d, S), self.rng).transpose(0, 2, 1)
            self.eps = np.concatenate([h, -h])
        else:
            self.eps = colored_noise(self.beta, (self.n, d, S), self.rng).transpose(0, 2, 1)
        return with_mean(self.mu, unit_sphere(self.mu[None] + self.sigma * self.eps))


class TAGeneric(TrajectoryAdaptation):
    """The vendored TrajectoryAdaptation, but for any latent dimension (audit R8).

    `vendor/crossembodiment/optim.py:303` hard-codes the noise shape `(n, S, 256)` because BFM-Zero's
    latents are 256-dim; our FB checkpoints have z_dim 100, so `--algo ta` broadcast-crashed. Only the
    `256` is replaced (by `self.mu.shape[1]`); the annealing arithmetic is inherited verbatim.
    """

    def ask(self) -> np.ndarray:
        it, M = self.it, self.iters
        sig = self.sigma * np.exp(-(M - (M - it)) / (self.beta1 * M)) * self.ta_h   # i = M - it counts down from M
        eps = self.rng.standard_normal((self.n, self.mu.shape[0], self.mu.shape[1]))
        return with_mean(self.mu, unit_sphere(self.mu[None] + sig[None, :, None] * eps))


@dataclasses.dataclass
class SeqScore:
    """What SequenceSearchLoop consumes: r (n_slots, S) per-step reward of the **optimised** objective,
    q (n_slots, S+1, obs_dim). The other objective is carried alongside so both are still reported."""
    r: np.ndarray
    q: np.ndarray
    cost: np.ndarray      # 1 - r.sum(1) / S, same as the loop computes (kept for the curve row)
    align: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(0))   # (n, align_steps) per-step cos
    align_cost: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(0))   # (n,)
    task_cost: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(0))    # (n,)
    hold: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(0))         # (n, S) the optimised blend
    hold_soft: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(0))     # (n, S) wide predicate ramp
    hold_strict: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(0))   # (n, S) 0/1 env predicate
    hold_cost: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(0))    # (n,)


class SeqAlignProblem:
    """Rolls candidate latent sequences from the expert episode's own initial state and scores every step
    against that episode's backward-map embedding of the next reference frame."""

    def __init__(self, agent: Any, refs: list[ExpertEpisode], envs: list[Any], device: str,
                 start_from: str = "auto", seed: int = 0, reset_seeds: int = 12,
                 objective: str = "reward", cost_seeds: tuple[int, ...] = (11, 12, 13, 14),
                 align_steps: int = 60, reward_scale: float = 8.0) -> None:
        self.agent, self.model, self.device = agent, agent._model, device
        self.refs, self.envs = refs, envs
        self.S = min(len(ep.ref_obs) - 1 for ep in refs)          # scored steps: s_1..s_S against g_1..g_S
        # Audit R6: reach episodes truncate at 100 steps, so steps beyond the horizon are never scored
        # (and dividing by them would floor the reward/hold costs away from 0).
        self.S = min(self.S, int(envs[0].max_episode_steps))
        self.align_steps = min(int(align_steps), self.S)          # frames used by the reference-anchored cost
        self.objective = objective
        self.cost_seeds = tuple(cost_seeds)
        self.reward_scale = float(reward_scale)
        self.want_align = objective not in ("reward", "hold")
        self.want_return = objective not in ("align", "hold")
        self.want_hold = objective in ("hold", "both")
        self.z_scale = float(np.sqrt(self.model.cfg.archi.z_dim))   # project_z radius: sqrt(z_dim)
        self.dim = int(self.model.cfg.archi.z_dim)
        # Bg[j, t] = B(g_{t+1}) for reference j: the embedding the action taken at step t should reach
        self.Bg = [embed(self.model, ep.ref_obs[1:self.S + 2], device)[:self.S] for ep in refs]
        self.starts = []
        for j, ep in enumerate(refs):
            env = envs[j]
            mode, s, resid = (start_from, seed, float("nan")) if start_from != "auto" else \
                select_start_mode(env, ep, seed=seed, reset_seeds=reset_seeds)
            self.starts.append((mode, s, resid))
        report = ", ".join(f"ep{j} {m}/seed{s} resid {r:.2e}" for j, (m, s, r) in enumerate(self.starts))
        print(f"   start state: {report}", flush=True)

    def rollouts_batch(self, ep: ExpertEpisode, Z: np.ndarray, envs: list[Any], j: int,
                       start_seed: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Every candidate rolled on reference j in lockstep; returns ((n, S+1, obs_dim), (n, S) env reward,
        (n, S) soft hold ramp, (n, S) strict 0/1 predicate), with the rows after an early termination left zero
        (they score 0, see `score`).

        `start_seed` switches the start state from the reference's own initial state to an ordinary
        ``env.reset(seed=start_seed)`` — that is the task-aware ('reward') cost, which must not be anchored to one
        cached episode's start. `ep` is unused in that mode.

        The actor runs ONCE per timestep for all n rollouts, so every candidate must own a DISTINCT env
        object (audit R1): two list entries pointing at one env would interleave both candidates' actions
        into a single shared trajectory. Upstream does the same in
        `vendor/crossembodiment/rollout.py` (BatchRollout); doing it here matters because one search generation
        is n x S policy calls otherwise — measured 90 s/iteration unbatched vs ~10 s batched, which is what makes
        the upstream budget (n 32, 24 iterations) affordable on this box.
        """
        n = len(Z)
        assert len(envs) == n and len({id(e) for e in envs}) == n, \
            "rollouts_batch: lockstep candidates must each own a distinct env object (audit R1)"
        mode, seed, _ = self.starts[j]
        obs = [np.asarray(env.reset(seed=start_seed)[0] if start_seed is not None
                          else restore_episode_start(env, ep, mode=mode, seed=seed), dtype=np.float32)
               for env in envs]
        out = np.zeros((n, self.S + 1, self.dim_ref), dtype=np.float32)
        rew = np.zeros((n, self.S), dtype=np.float64)
        hold = np.zeros((n, self.S), dtype=np.float64)
        strict = np.zeros((n, self.S), dtype=np.float64)
        out[:, 0] = np.stack(obs)
        alive = np.ones(n, dtype=bool)
        zt = torch.as_tensor(np.asarray(Z, dtype=np.float64) * self.z_scale, dtype=torch.float32, device=self.device)
        for t in range(self.S):
            if not alive.any():
                break
            with torch.no_grad():
                o = torch.as_tensor(np.stack(obs), dtype=torch.float32, device=self.device)
                acts = self.model.act(o, zt[:, t], mean=True).cpu().numpy()
            for i, env in enumerate(envs):
                if not alive[i]:
                    continue
                nxt, r, term, trunc, _i = env.step(acts[i])
                obs[i] = np.asarray(nxt, dtype=np.float32)
                out[i, t + 1] = obs[i]
                rew[i, t] = float(r)
                hold[i, t] = hold_signal(env)
                strict[i, t] = hold_signal(env, strict=True)
                if term or trunc:
                    alive[i] = False
        return out, rew, hold, strict

    @property
    def dim_ref(self) -> int:
        return self.refs[0].obs.shape[1]

    def align_r(self, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """per-step cos(B(s_{t+1}), B(g_{t+1})) averaged over references; padded/early-terminated steps score 0."""
        n = len(Z)
        A = self.align_steps
        r = np.zeros((n, A), dtype=np.float64)
        q0 = np.zeros((n, self.S + 1, self.dim_ref), dtype=np.float32)
        for j, ep in enumerate(self.refs):
            # Per-reference stride picks envs whose focus matches ref j (pool is sized slots*refs, so the
            # stride yields `slots` distinct envs); rollouts_batch asserts distinctness regardless (R1).
            envs_j = [self.envs[(i * len(self.refs) + j) % len(self.envs)] for i in range(n)]
            seqs, _rew, _hold, _pred = self.rollouts_batch(ep, Z, envs_j, j)
            win = seqs[:, 1:A + 1]                                     # s_{t+1} for t = 0..A-1
            Bs = embed(self.model, win.reshape(-1, self.dim_ref), self.device).reshape(n, A, self.dim)
            bg = self.Bg[j][:A].astype(np.float64)
            cos = np.einsum("nkd,kd->nk", Bs, bg) / (
                np.linalg.norm(Bs, axis=2) * np.linalg.norm(bg, axis=1)[None, :] + 1e-12)
            # padded steps (episode ended early) score 0: they cannot earn similarity they did not reach
            ok = np.linalg.norm(win, axis=2) > 0
            r += cos * ok
            if j == 0:
                q0 = seqs
        return r / len(self.refs), q0

    def return_r(self, Z: np.ndarray, want_q: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
        """per-step dense env reward of the same sequence rolled from each --cost-seeds reset, divided by the
        per-step reward ceiling. Averaging over resets is the point: the reference-anchored cost asks 'does this
        look like one cached episode from one start state', this asks 'does this return the task from the starts
        the evaluation will actually use'. Returns the first seed's observations too when the caller needs `q`."""
        n = len(Z)
        r = np.zeros((n, self.S), dtype=np.float64)
        q: np.ndarray | None = None
        for k, sd in enumerate(self.cost_seeds):
            # Audit R1: seed batches run sequentially and every env is reset at batch start, so reuse
            # the same first n (distinct) envs for every seed instead of the old aliasing modulo stride.
            envs_k = self.envs[:n]
            seqs, rew, _hold, _pred = self.rollouts_batch(self.refs[0], Z, envs_k, 0, start_seed=sd)
            r += rew / self.reward_scale
            if want_q and q is None:
                q = seqs
        return r / len(self.cost_seeds), q

    def hold_r(self, Z: np.ndarray, want_q: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """(soft, strict, obs): per-step hold signal from each --cost-seeds reset, averaged. `soft` is the wide
        predicate ramp, `strict` is the env's own predicate as 0/1 — see `hold_signal` and `HOLD_STRICT_WEIGHT` in
        so101_latent_search.py for why both are needed.

        This is the success-aligned cost. Dense reward and success are effectively decoupled on these checkpoints
        (Pearson -0.07 over the 2051 scored rows of rounds 1-4; every cell above 750 dense reward has success
        0.00), so maximising per-step reward is not maximising the task. A purely binary success cost is useless on
        its own (success is constant at 0 in 32 of the 46 cells that had >= 4 latents to compare, and a fixed z
        moves the cube at most 0.036 m in 150 steps), hence the blend."""
        n = len(Z)
        soft = np.zeros((n, self.S), dtype=np.float64)
        strict = np.zeros((n, self.S), dtype=np.float64)
        q: np.ndarray | None = None
        for k, sd in enumerate(self.cost_seeds):
            # Audit R1: same distinct-env reuse as return_r (see there).
            envs_k = self.envs[:n]
            seqs, _rew, hold, pred = self.rollouts_batch(self.refs[0], Z, envs_k, 0, start_seed=sd)
            soft += hold
            strict += pred
            if want_q and q is None:
                q = seqs
        m = float(len(self.cost_seeds))
        return soft / m, strict / m, q

    def score(self, Z: np.ndarray, want_align: bool | None = None, want_return: bool | None = None,
              want_hold: bool | None = None) -> SeqScore:
        """Z (n_slots, S, z_dim) on the unit sphere. `r` — the matrix the loop turns into the optimised cost — is
        the per-step cosine similarity in align mode, the normalized per-step reward in reward mode, and the hold
        predicate ramp in hold mode; every cost asked for is reported either way.
        """
        n = len(Z)
        want_align = self.want_align if want_align is None else want_align
        want_return = self.want_return if want_return is None else want_return
        want_hold = self.want_hold if want_hold is None else want_hold
        r_al: np.ndarray = np.zeros(0)
        r_tk: np.ndarray = np.zeros(0)
        r_h: np.ndarray = np.zeros(0)
        h_soft: np.ndarray = np.zeros(0)
        h_strict: np.ndarray = np.zeros(0)
        q = np.zeros((n, self.S + 1, self.dim_ref), dtype=np.float32)
        if want_align:
            r_al, q = self.align_r(Z)
        if want_return:
            r_tk, q_alt = self.return_r(Z, want_q=not want_align)
            if q_alt is not None:
                q = q_alt
        if want_hold:
            h_soft, h_strict, q_alt = self.hold_r(Z, want_q=not (want_align or want_return))
            r_h = (1.0 - HOLD_STRICT_WEIGHT) * h_soft + HOLD_STRICT_WEIGHT * h_strict
            if q_alt is not None:
                q = q_alt
        r = r_tk if self.objective == "reward" else r_h if self.objective == "hold" else r_al
        return SeqScore(r=r, q=q, cost=1.0 - r.sum(1) / r.shape[1], align=r_al,
                        align_cost=1.0 - r_al.mean(1) if r_al.size else np.zeros(0),
                        task_cost=1.0 - r_tk.mean(1) if r_tk.size else np.zeros(0),
                        hold=r_h, hold_soft=h_soft, hold_strict=h_strict,
                        hold_cost=1.0 - r_h.mean(1) if r_h.size else np.zeros(0))


def eval_seq(env: Any, model: Any, z_seq: np.ndarray, n_eps: int, seed0: int, is_lift: bool,
             z_scale: float = 1.0) -> dict[str, Any]:
    """Same seeded protocol as so101_latent_search.eval_z, but with one latent per step (the last one is held
    once the sequence runs out), so the single-z and sequence numbers come from identical episodes."""
    dev = str(next(model.parameters()).device)
    Z = torch.as_tensor(np.asarray(z_seq) * z_scale, dtype=torch.float32, device=dev)
    rewards, succ, min_dist = [], [], []
    for ep in range(n_eps):
        obs, _info = env.reset(seed=seed0 + ep)
        total, dist, lifted, done, t = 0.0, float("inf"), False, False, 0
        while not done:
            o = torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=dev).reshape(1, -1)
            with torch.no_grad():
                action = model.act(o, Z[min(t, len(Z) - 1):min(t, len(Z) - 1) + 1], mean=True).cpu().numpy()[0]
            obs, r, term, trunc, _i = env.step(action)
            total += float(r)
            t += 1
            if is_lift:
                cube = env.data.xpos[env.target_cube_id]
                # Audit C5 v2: xyz goal distance, not z-only (hold_signal imported above is already v2;
                # this eval-site predicate is kept in sync with it).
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


def tracking_seq(Bg: np.ndarray, window: int) -> np.ndarray:
    """Motivo's zero-shot tracking latent per step (its `tracking_inference`): z_t = mean of B(g_{t+1..t+window})."""
    S = Bg.shape[0]
    return np.stack([Bg[t:min(t + window, S)].mean(0) for t in range(S)])


def load_single_z(ckpt_dir: Path, task: str, phase: str) -> dict[str, np.ndarray]:
    """The single-z results for this (checkpoint, task) so the tiled comparison is measured on the same episodes.

    `--single-phase` is normally a phase NAME next to the other phases (`search_es`), but a path is also accepted:
    joining a path onto the checkpoint's grandparent directory silently produced a doubled component
    (`logs/latent_search/../logs/latent_search/...` -> `logs/logs/...`) and every tiled comparison row disappeared
    from eval.csv without a word, so both spellings are tried and a miss is reported.
    """
    cands = [ckpt_dir.parent.parent / phase / f"{ckpt_dir.parent.name}__{ckpt_dir.name}" / task,
             Path(phase) / f"{ckpt_dir.parent.name}__{ckpt_dir.name}" / task]
    for d in cands:
        path = d / "search_best.npz"
        if path.is_file():
            try:
                with np.load(path) as data:
                    names = [str(x) for x in data["z_names"]]
                    return {n: data["z_all"][i] for i, n in enumerate(names)}
            except (OSError, ValueError) as exc:
                print(f"   could not read {path}: {exc}", flush=True)
                return {}
    print(f"   !! no single-z result for {ckpt_dir.name}/{task} under {phase}; the tiled single-z comparison rows "
          f"will be missing (looked in {[str(d) for d in cands]})", flush=True)
    return {}


def run_task(args, agent, kind: str, task: str, out_root: Path) -> dict[str, Any]:
    stem = EXPERT_STEM.get(task, task)
    expert_path = os.path.join(args.expert_dir, f"expert_{stem}.npz")
    refs = load_expert_episodes(expert_path, args.ref_episodes, args.seq_steps + 1)
    if not refs:
        print(f"!! no expert episodes for {task} in {expert_path}", flush=True)
        return {}
    n_slots = args.n + 1
    envs = [make_eval_env(task, refs[i % len(refs)].focus_idx) for i in range(n_slots * len(refs))]
    proto_env = make_eval_env(task)
    problem = SeqAlignProblem(agent, refs, envs, args.device, start_from=args.start_from,
                              reset_seeds=args.reset_seeds, objective=args.objective,
                              cost_seeds=tuple(int(s) for s in str(args.cost_seeds).split(",") if s.strip()),
                              align_steps=args.align_steps,
                              reward_scale=8.0 if task.startswith("lift") else 2.5)
    S, dim = problem.S, problem.dim
    # the single-z run for this checkpoint/task: its `reward` latent is also the --start rewardz initialisation
    single = load_single_z(Path(args.ckpt), task, args.single_phase)
    SGL = float(np.sqrt(agent._model.cfg.archi.z_dim))

    # ---- start mu: the reference embeddings, unit-normalised (BFMTrack's init); --start mu|track|random|rewardz
    if args.start == "mu":
        mu0 = unit_sphere(problem.Bg[0].astype(np.float64))
    elif args.start == "track":
        mu0 = unit_sphere(tracking_seq(problem.Bg[0], args.er_window).astype(np.float64))
    elif args.start == "rewardz":
        # hold the production reward-inference latent over all steps and refine it (start cost == its align cost)
        if "reward" not in single:
            raise SystemExit(f"--start rewardz needs the reward-inference latent: no single-z result for "
                             f"{Path(args.ckpt).name}/{task} under --single-phase {args.single_phase}")
        mu0 = unit_sphere(np.repeat((single["reward"] / SGL)[None], S, axis=0))
    else:
        rng = np.random.default_rng(args.seed)
        mu0 = unit_sphere(rng.standard_normal((S, dim)))
    print(f"\n=== {task}: {S} steps x {dim}-d latents, {args.algo} n={args.n} iters={args.iters} "
          f"sigma={args.sigma} lr={args.lr} beta={args.beta} start={args.start} objective={args.objective}", flush=True)

    if args.algo == "lso":
        opt = LSOGeneric(mu0, sigma=args.sigma, lr=args.lr, n=args.n, seed=args.seed, beta=args.beta,
                         gamma=args.gamma, rank=args.rank, antithetic=args.antithetic)
    else:
        opt = TAGeneric(mu0, sigma=args.sigma, n=args.n, iters=args.iters, seed=args.seed,
                        beta1=args.ta_beta1, beta2=args.ta_beta2, temp=args.ta_temp)

    sc0 = problem.score(with_mean(mu0, np.zeros((args.n, S, dim)))[0:1], want_align=True, want_return=True,
                        want_hold=True)
    start_cost = float(sc0.cost[0])
    print(f"   start sequence cost {start_cost:.4f} ({args.objective}), mean per-step score {1 - start_cost:.4f}",
          flush=True)
    if args.objective in ("align", "both") and np.size(sc0.align_cost):
        sa = float(sc0.align_cost[0])
        print(f"   ⚠️ align objective (audit C6): start align {sa:.4f} "
              f"({'coarse-improvement range' if sa > 0.15 else 'SATURATED range <= 0.15'}); "
              "adoption still requires the held-out gate", flush=True)
    best = {"cost": start_cost, "z": mu0.copy(), "it": -1, "src": f"start:{args.start}", "q": sc0.q[0]}

    def row(loop: SequenceSearchLoop, it: int, sc: SeqScore, costs: np.ndarray) -> dict[str, Any]:
        sample = costs[1:]
        return {"it": it, "cost_min": float(sample.min()), "cost_mean": float(sample.mean()),
                "cost_max": float(sample.max()), "mu_cost": float(costs[0]), "sigma": float(getattr(opt, "sigma", np.nan)),
                "best_cost": float(loop.best["cost"]), "best_it": int(loop.best["it"]),
                "best_src": loop.best["src"], "r_mean": float(sc.r[1:].mean())}

    next_report = [0]

    def report(loop: SequenceSearchLoop, it: int, sc: SeqScore, costs: np.ndarray, row: dict[str, Any]) -> None:
        if it >= next_report[0] or it == args.iters - 1:
            print(f"   it {it + 1:3d}/{args.iters}  mean {costs[1:].mean():.4f}  best sample {costs[1:].min():.4f}"
                  f"  mu {costs[0]:.4f}  overall best {float(loop.best['cost']):.4f} "
                  f"(it {int(loop.best['it']) + 1}, {loop.best['src']})", flush=True)
            next_report[0] = it + args.report_every

    t0 = time.time()
    # the loop turns r into costs with its own S, so it must be given the length of the r the objective produces
    # S must be the number of COLUMNS of the per-step matrix `score` returns for this objective: align scores
    # align_steps frames, reward/hold score the whole S-step sequence. Using the wrong divisor makes the recorded
    # cost meaningless (measured on smoke_hold_seq: a sequence printed as "best 0.5468" re-scored to hold 0.988,
    # because the loop divided a 150-column sum by 60). The ranking is unaffected - the divisor is a constant -
    # but every printed and stored cost number was on the wrong scale.
    s_score = problem.align_steps if args.objective in ("align", "both") else S
    loop = SequenceSearchLoop(opt, problem.score, args.iters, s_score, best, row=row, report=report)
    best = loop.run()
    secs = time.time() - t0
    print(f"   best sequence cost {best['cost']:.4f} after {args.iters} iterations "
          f"({(args.n + 1) * args.iters} rollouts x {len(refs)} refs, {secs:.0f} s)", flush=True)

    # ---- evaluation: the searched sequences, the tiled single-z latents, and the zero-shot tracking latent
    # every candidate is stored on the UNIT sphere (LSO's convention); the policy gets sqrt(z_dim) * z, which is
    # metamotivo's project_z radius - the analogue of upstream's z_scale=16 for the 256-dim M-1 latents.
    cands: dict[str, np.ndarray] = {
        "seq_best": np.asarray(best["z"], dtype=np.float64),
        # Audit C6: the START sequence is evaluated as a candidate so the acceptance gate below has
        # a start latent to beat on held-out episodes (seq_mu is the final mean, not the start).
        "start_seq": np.asarray(mu0, dtype=np.float64),
        "seq_mu": np.asarray(opt.mu, dtype=np.float64),
        "track": unit_sphere(tracking_seq(problem.Bg[0], args.er_window).astype(np.float64)),
        "random_seq": unit_sphere(np.random.default_rng(args.seed + 1).standard_normal((S, dim))),
    }
    for name, z in single.items():
        if name in ("search", "search_mean_z", "reward", "goal"):
            cands[f"single_{name}"] = np.repeat((np.asarray(z, dtype=np.float64) / SGL)[None], S, axis=0)

    # the hybrid row: the searched per-step latents for the first steps, then the production latent for the rest
    # of the episode. Built at EPISODE length (not S) because eval_seq indexes one latent per step and holds the
    # last one; rows on the unit sphere are the searched ones, the tail is reward_z / SGL so that the sqrt(z_dim)
    # scale applied at act time reproduces the production latent exactly.
    if "reward" in single:
        ep_len = 200 if task.startswith("lift") else 100
        tail = np.repeat((np.asarray(single["reward"], dtype=np.float64) / SGL)[None], ep_len, axis=0)
        n_pre = min(S, 60)
        cands["hybrid"] = np.vstack([np.asarray(best["z"], dtype=np.float64)[:n_pre], tail[n_pre:ep_len]])
        cands["hybrid_tail_only"] = tail[:ep_len]

    results: dict[str, Any] = {}
    for name, z_seq in cands.items():
        sc = problem.score(z_seq[None], want_align=True, want_return=True, want_hold=True)
        align, task_cost, hold_cost = float(sc.align_cost[0]), float(sc.task_cost[0]), float(sc.hold_cost[0])
        # hold_soft / hold_strict are per-step (n, S); report the mean over the scored horizon, which is the same
        # quantity the cost optimises (align_cost / task_cost / hold_cost are already (n,) aggregates).
        hold_soft = float(np.mean(sc.hold_soft[0])) if np.size(sc.hold_soft) else float("nan")
        hold_strict = float(np.mean(sc.hold_strict[0])) if np.size(sc.hold_strict) else float("nan")
        ev = eval_seq(proto_env, agent._model, z_seq, args.eval_episodes, args.eval_seed, task.startswith("lift"),
                      z_scale=SGL)
        ev["align_cost"] = align
        ev["task_cost"] = task_cost
        ev["hold_cost"] = hold_cost
        ev["hold_soft"] = hold_soft
        ev["hold_strict"] = hold_strict
        results[name] = ev
        print(f"   {name:18s} align {align:.3f}  task {task_cost:.3f}  hold {hold_cost:.3f}/{hold_strict:.3f}   "
              f"reward {ev['reward_mean']:7.1f} +- {ev['reward_std']:6.1f}   succ {ev['success_rate']:.2f}", flush=True)
    # Audit C6 acceptance gate (sequence analogue): seq_best is adopted only if it beats the start
    # sequence on held-out eval episodes (eval seeds, disjoint from cost seeds) on the primary metric.
    primary_metric = "success_rate" if args.objective == "hold" else "reward_mean"
    gate: dict[str, Any] = {"primary_metric": primary_metric, "start_z": "start_seq", "adopted": None,
                            "note": "not evaluable (no eval episodes)"}
    if args.eval_episodes and "seq_best" in results and "start_seq" in results:
        s_ev, b_ev = results["start_seq"], results["seq_best"]
        if primary_metric == "success_rate":
            adopted = (b_ev["success_rate"], b_ev["reward_mean"]) > (s_ev["success_rate"], s_ev["reward_mean"])
        else:
            adopted = b_ev["reward_mean"] > s_ev["reward_mean"]
        gate = {"primary_metric": primary_metric, "start_z": "start_seq", "searched_z": "seq_best",
                "start_primary": float(s_ev[primary_metric]), "search_primary": float(b_ev[primary_metric]),
                "start_reward_mean": float(s_ev["reward_mean"]), "search_reward_mean": float(b_ev["reward_mean"]),
                "start_success_rate": float(s_ev["success_rate"]), "search_success_rate": float(b_ev["success_rate"]),
                "adopted": bool(adopted),
                "note": ("adopt searched sequence" if adopted
                         else "REJECT searched sequence on held-out eval; keep the start sequence"),
                "eval_seeds": f"{args.eval_seed}..{args.eval_seed + args.eval_episodes - 1}"}
        print(f"   acceptance gate ({primary_metric}): start {gate['start_primary']:.4g} vs "
              f"searched {gate['search_primary']:.4g} -> adopted={adopted}", flush=True)
    proto_env.close()

    label = f"{Path(args.ckpt).parent.name}__{Path(args.ckpt).name}"
    out = out_root / label / task
    rec = RunRecorder(str(out))
    rec.npz("seq_best", z=np.asarray(best["z"], dtype=np.float32),
            cost=np.array([float(best["cost"])]), it=np.array([int(best["it"])]),
            adopted=np.array([1 if gate.get("adopted") else 0]),
            primary_metric=np.array([primary_metric]),
            z_mu=np.asarray(opt.mu, dtype=np.float32), start_mu=mu0.astype(np.float32))
    rec.curve(loop.curve)
    rec.z_trace([float(c["mu_cost"]) for c in loop.curve], [float(c["best_cost"]) for c in loop.curve])
    rec.eval_csv(["z", "align_cost", "task_cost", "hold_cost", "hold_soft", "hold_strict", "reward_mean",
                  "reward_std", "success_rate", "min_goal_dist"],
                 [[k, v["align_cost"], v["task_cost"], v["hold_cost"], v["hold_soft"], v["hold_strict"],
                   v["reward_mean"], v["reward_std"],
                   v["success_rate"], v["min_goal_dist_mean"]] for k, v in results.items()])
    summary = {"task": task, "checkpoint": str(args.ckpt), "kind": kind, "algo": args.algo, "n": args.n,
               "iters": args.iters, "sigma": args.sigma, "lr": args.lr, "beta": args.beta, "gamma": args.gamma,
               "start": args.start, "seq_steps": S, "z_dim": dim, "z_scale": SGL, "ref_episodes": len(refs),
               "expert": expert_path, "start_cost": start_cost, "best_cost": float(best["cost"]),
               "best_it": int(best["it"]), "search_seconds": round(secs, 1), "eval_episodes": args.eval_episodes,
               "eval_seed": args.eval_seed, "objective": args.objective, "primary_metric": primary_metric,
               "align_role": "diagnostic only (audit C6)", "acceptance_gate": gate,
               # Audit C3 Track F: a fixed sequence evaluated on many resampled reach goals.
               "protocol": "Track F (fixed sequence, seeded episodes)"
                           + ("; reach rows: fixed-sequence compromise — not production-comparable"
                              if not task.startswith("lift") else ""),
               "cost_seeds": list(args.cost_seeds.split(",")),
               "align_steps": problem.align_steps, "results": results}
    rec.summary(summary)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, help="checkpoint dir (…/ckpt_snapshot/fb_best)")
    p.add_argument("--tasks", nargs="+", default=["lift_center", "lift_left", "lift_right", "lift_far_left",
                                                  "lift_far_right", "reach"])
    p.add_argument("--expert-dir", default="/mnt/idlab-nas/users/charles/robo-arm-fbcpr/data/expert")
    p.add_argument("--algo", choices=["lso", "ta"], default="lso")
    p.add_argument("--n", type=int, default=32, help="sampled sequences per iteration (slots = n + 1)")
    p.add_argument("--iters", type=int, default=24, help="BFMTrack's default")
    p.add_argument("--sigma", type=float, default=0.0125, help="BFMTrack's default on the unit sphere")
    p.add_argument("--lr", type=float, default=0.00625, help="BFMTrack's default")
    p.add_argument("--beta", type=float, default=1.0, help="noise colour along time: 0 white, 1 pink, 2 red")
    p.add_argument("--gamma", type=float, default=0.97, help="credit discount for the returns-to-go")
    p.add_argument("--rank", action="store_true", help="per-step centred ranks instead of leave-one-out advantages")
    p.add_argument("--antithetic", action="store_true", help="mirrored noise pairs (needs even --n)")
    p.add_argument("--ta-beta1", type=float, default=0.85)
    p.add_argument("--ta-beta2", type=float, default=0.9)
    p.add_argument("--ta-temp", type=float, default=0.05)
    p.add_argument("--start", choices=["mu", "track", "random", "rewardz"], default="mu",
                   help="mu = B(g_t+1) (BFMTrack), track = window-mean tracking latent, random = unit sphere, "
                        "rewardz = the tiled reward-inference latent refined by the search")
    p.add_argument("--er-window", type=int, default=8, help="window of the zero-shot tracking latent (paper: 8)")
    p.add_argument("--seq-steps", type=int, default=60, help="control steps per sequence (one latent each)")
    p.add_argument("--objective", choices=["align", "reward", "hold", "both"], default="reward",
                   help="align = 1 - mean cos(B(s_t), B(g_t)) against the cached episodes from their own start "
                        "state; reward = the env's normalized per-step return from --cost-seeds resets "
                        "(task-aware, reference-free); both = score both, optimise align")
    p.add_argument("--cost-seeds", default="11,12,13,14",
                   help="reset seeds the 'reward' cost averages over, disjoint from --eval-seed")
    p.add_argument("--align-steps", type=int, default=60,
                   help="frames used by the reference-anchored cost (the report column), independent of --seq-steps")
    p.add_argument("--ref-episodes", type=int, default=2)
    p.add_argument("--start-from", choices=["auto", "physics", "reset"], default="auto")
    p.add_argument("--reset-seeds", type=int, default=12)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--eval-seed", type=int, default=1000)
    p.add_argument("--single-phase", default="search_es", help="where the single-z search_best.npz lives")
    p.add_argument("--report-every", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default="../logs/latent_search/search_seq")
    p.add_argument("--allow-align-objective", action="store_true",
                   help="audit C6: explicitly allow an align-optimising run (diagnostic only; "
                        "adoption still requires the held-out gate). Without this, "
                        "--objective align|both is refused before any loading.")
    args = p.parse_args()
    # Audit R8: antithetic LSO ask() yields mean + 2*floor(n/2) sequences, so an odd --n would silently
    # drop a sample. Fail at parse time, before any loading (upstream asserts the same).
    if args.antithetic and args.n % 2:
        p.error("--antithetic needs an even --n")
    if args.objective in ("align", "both") and not args.allow_align_objective:
        p.error("audit C6: --objective align|both is no longer a decision objective (align is "
                "goal-blind and saturated below ~0.05). Use --objective reward (primary=reward) "
                "or --objective hold (primary=success), or pass --allow-align-objective for a "
                "coarse-improvement diagnostic run.")

    agent, kind = load_agent(args.ckpt, args.device)
    print(f"loaded {kind} checkpoint {args.ckpt} (z_dim {agent._model.cfg.archi.z_dim}, "
          f"seq_length {agent._model.cfg.seq_length})", flush=True)
    out_root = Path(args.out)
    all_rows = {}
    for task in args.tasks:
        s = run_task(args, agent, kind, task, out_root)
        if s:
            all_rows[task] = {k: v["reward_mean"] for k, v in s["results"].items()}
    try:
        with open(out_root / f"{Path(args.ckpt).name}_all.json", "w") as fh:
            json.dump(all_rows, fh, indent=2)
    except OSError as exc:
        print(f"could not write the summary: {exc}", flush=True)


if __name__ == "__main__":
    main()
