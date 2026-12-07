#!/usr/bin/env python
# ruff: noqa: I001  # the sys.path shim sits between the import blocks, same convention as src/fb_train.py
"""Why does the sequence the hold search scored 0.547 re-score to 0.988?

The smoke run `logs/latent_search/smoke_hold_seq/ckpt_v3__fb_best/lift_left` printed
   start sequence cost 0.9798 (hold) ... overall best 0.5468 (it 4, sample)
and then evaluated that very sequence with the same cost at hold 0.988. This probe re-scores the stored
`seq_best.npz` latent in three ways to find where the two numbers come from:
  A. one row (the way the evaluation calls it),
  B. 17 rows (the way the search calls it: mu + 16 samples), with every row equal to seq_best,
  C. the exact search population if it is still on disk, otherwise the stored mu plus 16 fresh LSO draws.
It also prints the per-step hold so a masked/padding bug would be visible.

Run from src/:  CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl ../.venv/bin/python ../temp/probe_hold_seq.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))
from latent_search.so101_latent_search import (  # pyright: ignore[reportMissingImports]  # noqa: E402
    load_agent, load_expert_episodes, make_eval_env)
from latent_search.so101_seq_search import SeqAlignProblem  # pyright: ignore[reportMissingImports]  # noqa: E402

NAS = Path("/mnt/idlab-nas/users/charles/robo-arm-fbcpr")
RUN = SRC.parent / "logs/latent_search/smoke_hold_seq/ckpt_v3__fb_best/lift_left"
CKPT = SRC.parent / "logs/latent_search/ckpt_v3/fb_best"


def main() -> None:
    DEV = "cuda" if __import__("os").environ.get("PROBE_GPU") else "cpu"
    agent, kind = load_agent(str(CKPT), DEV)
    # refs are loaded with max_steps = 150 exactly as the run does, so SeqAlignProblem.S == 150
    refs = load_expert_episodes(str(NAS / "data/expert/expert_lift_left.npz"), 4, 150)
    S = 150  # the run's --seq-steps, so SeqAlignProblem.S matches
    envs = [make_eval_env("lift_left", refs[i % len(refs)].focus_idx) for i in range(17)]
    problem = SeqAlignProblem(agent, refs, envs, DEV, objective="hold", cost_seeds=(11, 12, 13, 14),
                              align_steps=60)
    z = np.load(RUN / "seq_best.npz")["z"].astype(np.float64)
    mu = np.load(RUN / "seq_best.npz")["z_mu"].astype(np.float64)
    print(f"kind={kind} S={problem.S} z shape {z.shape} |z| per step "
          f"min {np.linalg.norm(z, axis=1).min():.4f} max {np.linalg.norm(z, axis=1).max():.4f}")

    for label, Z in (("A one row", z[None]), ("B 17 identical rows", np.repeat(z[None], 17, 0)),
                     ("C mu + 16 copies of mu", np.repeat(mu[None], 17, 0))):
        sc = problem.score(Z, want_align=False, want_return=False, want_hold=True)
        per = sc.hold.mean(axis=1)
        print(f"{label:24s} hold_cost {sc.hold_cost[:4]}  mean per step {np.round(per[:4], 4)}")

    # per-step profile of the searched sequence, first cost seed only, to see where hold is earned
    n = 1
    for k, sd in enumerate(problem.cost_seeds):
        envs_k = [problem.envs[(i * len(problem.cost_seeds) + k) % len(problem.envs)] for i in range(n)]
        # rollouts_batch returns (obs, dense reward, soft hold ramp, strict env predicate)
        _seqs, rew, hold, _pred = problem.rollouts_batch(problem.refs[0], z[None], envs_k, 0, start_seed=sd)
        nz = np.flatnonzero(hold[0] > 0)
        print(f"seed {sd}: hold sum {hold[0].sum():.2f}/{S}  nonzero steps {nz[:6]}..{nz[-6:] if len(nz) else '-'}"
              f"  max hold {hold[0].max():.3f}  reward sum {rew[0].sum():.1f}")


main()
